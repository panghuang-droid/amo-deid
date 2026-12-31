"""六类脱敏算子：keep / delete / typed_mask / generalize / pseudonymize /
semantic_replace。

每个算子都是纯函数式实现：输入实体与上下文，返回**替换字符串**，
不直接修改文档。文本拼接与偏移重算统一由 spans.py 完成，保证可追溯。
"""

from __future__ import annotations

import datetime
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import lexicon
from .config import PolicyConfig
from .schema import ActionType, RiskClass, SensitiveEntity

MASK_LABEL_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,39}$")


@dataclass
class OpContext:
    doc_id: str
    text: str
    entity: SensitiveEntity
    params: Dict[str, Any] = field(default_factory=dict)
    config: PolicyConfig = field(default_factory=PolicyConfig)
    pseudonym_map: Dict[str, str] = field(default_factory=dict)
    date_shift_days: int = 0


@dataclass
class OpOutput:
    replacement: str
    note: str = ""
    ok: bool = True


def _mask_label(entity: SensitiveEntity) -> str:
    return lexicon.MASK_LABELS.get(entity.type, "IDENTIFIER")


def _render_mask(label: str, style: str) -> str:
    if not MASK_LABEL_PATTERN.match(label):
        label = "IDENTIFIER"
    if style == "angle":
        return "<{}>".format(label)
    return "[{}]".format(label)


def _fallback_mask(ctx: OpContext, note: str) -> OpOutput:
    return OpOutput(
        replacement=_render_mask(_mask_label(ctx.entity), ctx.config.mask_style),
        note=note,
        ok=False,
    )


# ---------------------------------------------------------------------------
# 1. keep
# ---------------------------------------------------------------------------
def op_keep(ctx: OpContext) -> OpOutput:
    return OpOutput(replacement=ctx.entity.text, note="kept")


# ---------------------------------------------------------------------------
# 2. delete
# ---------------------------------------------------------------------------
def op_delete(ctx: OpContext) -> OpOutput:
    return OpOutput(replacement="", note="deleted")


# ---------------------------------------------------------------------------
# 3. typed_mask
# ---------------------------------------------------------------------------
def op_typed_mask(ctx: OpContext) -> OpOutput:
    requested = ctx.params.get("label")
    label = requested if isinstance(requested, str) and requested.strip() else ""
    if label and not MASK_LABEL_PATTERN.match(label.strip()):
        return OpOutput(
            replacement=_render_mask(_mask_label(ctx.entity), ctx.config.mask_style),
            note="invalid_mask_label_fallback",
            ok=False,
        )
    label = label or _mask_label(ctx.entity)
    return OpOutput(
        replacement=_render_mask(label.strip(), ctx.config.mask_style),
        note="masked",
    )


# ---------------------------------------------------------------------------
# 4. generalize
# ---------------------------------------------------------------------------
AGE_PATTERN = re.compile(r"(\d{1,3})")
ZIP_PATTERN = re.compile(r"\b(\d{3})(\d{2})(?:-(\d{4}))?\b")


def _generalize_date(ctx: OpContext) -> OpOutput:
    parts = lexicon.parse_date_parts(ctx.entity.text)
    if parts is None:
        return _fallback_mask(ctx, "date_unparsed_fallback_mask")
    year, _, _ = parts
    return OpOutput(replacement=str(year), note="date_to_year")


def _generalize_age(ctx: OpContext) -> OpOutput:
    match = AGE_PATTERN.search(ctx.entity.text)
    if not match:
        return _fallback_mask(ctx, "age_unparsed_fallback_mask")
    value = int(match.group(1))
    if value < 0 or value > 120:
        return _fallback_mask(ctx, "age_out_of_range_fallback_mask")
    lower = (value // 10) * 10
    band = "{}-{}".format(lower, lower + 9)
    # 保留可读性的同时避免替换结果包含原始表面形式（如 "29-year-old"
    # 不能作为 "20-29-year-old" 的子串继续出现）
    suffix = ctx.entity.text[match.end():]
    if suffix:
        return OpOutput(replacement="{} years old".format(band),
                        note="age_to_decade")
    return OpOutput(replacement=band, note="age_to_decade")


def _generalize_zip(ctx: OpContext) -> OpOutput:
    match = ZIP_PATTERN.search(ctx.entity.text)
    if not match:
        return _fallback_mask(ctx, "zip_unparsed_fallback_mask")
    return OpOutput(
        replacement="{}**".format(match.group(1)), note="zip_to_prefix")


def _generalize_location(ctx: OpContext) -> OpOutput:
    if ZIP_PATTERN.fullmatch(ctx.entity.text.strip()):
        return _generalize_zip(ctx)
    return OpOutput(
        replacement="the wider metropolitan area", note="location_coarsened")


def _generalize_occupation(ctx: OpContext) -> OpOutput:
    lowered = ctx.entity.text.lower()
    for keyword, category in lexicon.OCCUPATION_GENERALIZE.items():
        if keyword in lowered:
            return OpOutput(replacement=category, note="occupation_to_category")
    return OpOutput(replacement="a worker in a non-clinical sector",
                    note="occupation_coarsened_default")


def op_generalize(ctx: OpContext) -> OpOutput:
    entity_type = ctx.entity.type
    if entity_type == "DATE":
        return _generalize_date(ctx)
    if entity_type == "AGE":
        return _generalize_age(ctx)
    if entity_type == "ZIP":
        return _generalize_zip(ctx)
    if entity_type == "GEOGRAPHIC_LOCATION":
        return _generalize_location(ctx)
    if entity_type == "OCCUPATION":
        return _generalize_occupation(ctx)
    if entity_type == "ORGANIZATION":
        return OpOutput(replacement="an organization",
                        note="organization_coarsened")
    if entity_type == "DEMOGRAPHIC":
        return OpOutput(replacement="a personal characteristic",
                        note="demographic_coarsened")
    return _fallback_mask(ctx, "generalize_unsupported_fallback_mask")


# ---------------------------------------------------------------------------
# 5. pseudonymize（同一文档内保持一致映射）
# ---------------------------------------------------------------------------
def _stable_digest(doc_id: str, entity_type: str, surface: str) -> str:
    payload = "{}|{}|{}".format(doc_id, entity_type, surface).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pick_unique(pool: List[str], digest: str, key: str,
                 used: Dict[str, str],
                 forbidden: Optional[set] = None) -> str:
    used_values = set(used.values())
    forbidden = forbidden or set()
    length = len(pool)
    offset = int(digest[:8], 16) % length
    for step in range(length):
        candidate = pool[(offset + step) % length]
        if candidate.lower() in forbidden:
            continue
        if candidate not in used_values or used.get(key) == candidate:
            return candidate
    return pool[offset]


def _pseudo_name(ctx: OpContext, digest: str) -> str:
    forbidden = {ctx.entity.text.strip().lower()}
    first = _pick_unique(lexicon.PSEUDONYM_FIRST_NAMES, digest,
                         "first|" + digest, ctx.pseudonym_map, forbidden)
    last = _pick_unique(lexicon.PSEUDONYM_LAST_NAMES, digest[8:16],
                        "last|" + digest, ctx.pseudonym_map, forbidden)
    return "{} {}".format(first, last)


def _pseudo_date(ctx: OpContext, digest: str) -> OpOutput:
    parts = lexicon.parse_date_parts(ctx.entity.text)
    if parts is None:
        return _fallback_mask(ctx, "date_unparsed_fallback_mask")
    year, month, day = parts
    try:
        shifted = datetime.date(year, month, day) + datetime.timedelta(
            days=ctx.date_shift_days)
    except ValueError:
        return _fallback_mask(ctx, "date_invalid_fallback_mask")
    return OpOutput(replacement=shifted.isoformat(), note="date_shifted")


def op_pseudonymize(ctx: OpContext) -> OpOutput:
    entity = ctx.entity
    digest = _stable_digest(ctx.doc_id, entity.type, entity.text)
    cache_key = "{}|{}".format(entity.type, entity.text.lower())
    cached = ctx.pseudonym_map.get(cache_key)
    if cached is not None:
        return OpOutput(replacement=cached, note="pseudonym_reused")

    entity_type = entity.type
    if entity_type == "NAME":
        replacement = _pseudo_name(ctx, digest)
    elif entity_type == "MRN":
        replacement = "MRN-{:06d}".format(int(digest[:6], 16) % 1000000)
    elif entity_type == "ID_NUMBER":
        replacement = "ID-{:06d}".format(int(digest[:6], 16) % 1000000)
    elif entity_type == "SSN":
        replacement = "999-99-{:04d}".format(int(digest[:4], 16) % 10000)
    elif entity_type == "PHONE":
        replacement = "555-01{:02d}".format(int(digest[:4], 16) % 100)
    elif entity_type == "EMAIL":
        replacement = "user{}@example.org".format(digest[:6])
    elif entity_type == "ADDRESS":
        replacement = "{} Example Street".format(int(digest[:3], 16) % 900 + 100)
    elif entity_type == "HOSPITAL":
        replacement = _pick_unique(
            lexicon.PSEUDONYM_HOSPITALS, digest, cache_key,
            ctx.pseudonym_map, {entity.text.strip().lower()})
    elif entity_type == "ORGANIZATION":
        replacement = _pick_unique(
            lexicon.PSEUDONYM_ORGANIZATIONS, digest, cache_key,
            ctx.pseudonym_map, {entity.text.strip().lower()})
    elif entity_type == "DEMOGRAPHIC":
        replacement = "a personal characteristic"
    elif entity_type == "GEOGRAPHIC_LOCATION":
        replacement = _pick_unique(
            lexicon.PSEUDONYM_CITIES, digest, cache_key,
            ctx.pseudonym_map, {entity.text.strip().lower()})
    elif entity_type == "URL":
        replacement = "https://example.org/redacted"
    elif entity_type == "DATE":
        output = _pseudo_date(ctx, digest)
        if output.replacement:
            ctx.pseudonym_map[cache_key] = output.replacement
        return output
    elif entity_type == "OCCUPATION":
        replacement = "a healthcare-adjacent worker"
    elif entity_type == "ZIP":
        replacement = "{:03d}**".format(int(digest[:3], 16) % 1000)
    elif entity_type == "AGE":
        return _generalize_age(ctx)
    else:
        return _fallback_mask(ctx, "pseudonymize_unsupported_fallback_mask")

    if replacement.strip().lower() == entity.text.strip().lower():
        return _fallback_mask(ctx, "pseudonym_collision_fallback_mask")

    ctx.pseudonym_map[cache_key] = replacement
    return OpOutput(replacement=replacement, note="pseudonymized")


# ---------------------------------------------------------------------------
# 6. semantic_replace
# ---------------------------------------------------------------------------
def op_semantic_replace(ctx: OpContext) -> OpOutput:
    entity_type = ctx.entity.type
    template = lexicon.SEMANTIC_REPLACEMENTS.get(entity_type)
    if template is None:
        return _fallback_mask(ctx, "semantic_unsupported_fallback_mask")
    if entity_type == "OCCUPATION":
        for keyword, category in lexicon.OCCUPATION_GENERALIZE.items():
            if keyword in ctx.entity.text.lower():
                return OpOutput(replacement=category,
                                note="occupation_semantic_category")
    return OpOutput(replacement=template, note="semantic_replaced")


OPERATORS: Dict[str, Callable[[OpContext], OpOutput]] = {
    ActionType.KEEP.value: op_keep,
    ActionType.DELETE.value: op_delete,
    ActionType.TYPED_MASK.value: op_typed_mask,
    ActionType.GENERALIZE.value: op_generalize,
    ActionType.PSEUDONYMIZE.value: op_pseudonymize,
    ActionType.SEMANTIC_REPLACE.value: op_semantic_replace,
}


def run_operator(ctx: OpContext) -> OpOutput:
    """执行算子；未知动作走掩码回退并记录原因。"""
    action = ctx.params.get("__action__", "")
    handler = OPERATORS.get(action)
    if handler is None:
        return _fallback_mask(ctx, "unknown_action_fallback_mask")
    try:
        return handler(ctx)
    except Exception as exc:  # 算子内部异常一律回退为掩码，避免敏感原文残留
        return _fallback_mask(
            ctx, "operator_exception_fallback_mask:{}".format(type(exc).__name__))
