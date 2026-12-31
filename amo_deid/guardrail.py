"""确定性硬护栏。

护栏优先级高于审计器和策略：LLM 的投票、建议或"重新解释"都不能让
高风险直接标识符以 keep / 语义替换等方式绕过。所有拦截都返回可记录的
规则编号与原因。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import ops
from .config import PolicyConfig
from .schema import (
    ActionType,
    DocumentState,
    GuardrailDecision,
    RiskClass,
    SensitiveEntity,
    Tier,
)

PLACEHOLDER_PATTERN = re.compile(r"^(?:\[[A-Z][A-Z0-9_]{0,39}\]|<[A-Z][A-Z0-9_]{0,39}>)$")
MAX_REPLACEMENT_LENGTH = 120

# 明确、可复现的高风险内容规则：只有命中这些规则的实体才不可覆盖地禁止 keep。
# 键为规则编号，值为 (允许触发的实体类型集合, 内容正则)。
HIGH_RISK_CONTENT_RULES: Dict[str, Tuple[frozenset, "re.Pattern[str]"]] = {
    "R_MRN": (frozenset({"MRN", "ID_NUMBER"}),
              re.compile(r"\bMRN[:\s#-]*[A-Z]{0,3}\d{5,8}\b", re.IGNORECASE)),
    "R_SSN": (frozenset({"SSN"}),
              re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    "R_EMAIL": (frozenset({"EMAIL"}),
                re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    "R_PHONE": (frozenset({"PHONE"}),
                re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,4}"
                           r"\d{2,4}\b")),
}


def high_risk_rule_of(entity: SensitiveEntity) -> str:
    """返回命中的高风险内容规则编号；未命中返回空串。

    只在实体类型与规则允许的类型集合匹配时生效，避免把日期、
    版本号等纯数字片段误判为电话。
    """
    for rule_id, (types, pattern) in HIGH_RISK_CONTENT_RULES.items():
        if entity.type not in types:
            continue
        if pattern.search(entity.text or ""):
            return rule_id
    return ""


@dataclass
class ActionRequest:
    entity_id: str
    action: str
    params: Dict[str, Any] = field(default_factory=dict)
    replacement: str = ""
    reason: str = ""
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "action": self.action,
            "params": dict(self.params),
            "replacement": self.replacement,
            "reason": self.reason,
            "source": self.source,
        }


def _contains_source(replacement: str, surface: str) -> bool:
    if not surface or not replacement:
        return False
    return surface.strip().lower() in replacement.lower()


class Guardrail:
    """规则化护栏。规则编号用于日志、测试与论文报告。"""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    # -- 单条检查 -----------------------------------------------------------
    def check(
        self,
        state: DocumentState,
        entity: SensitiveEntity,
        action: str,
        replacement: str,
        tier: Tier,
    ) -> GuardrailDecision:
        risk = self.config.risk_class_of(entity.type)

        # G1 隐私档位范围
        if not self.config.in_tier_scope(entity.type, tier):
            return GuardrailDecision(
                allowed=False, rule_id="G1_tier_scope",
                reason="实体类型 {} 不在隐私档位 {} 的处理范围内".format(
                    entity.type, tier.value),
                entity_id=entity.entity_id, action=action)

        # G2 临床内容保护（比动作合法集更具体，优先判断）
        if (self.config.protect_clinical
                and risk == RiskClass.CLINICAL.value
                and action != ActionType.KEEP.value):
            return GuardrailDecision(
                allowed=False, rule_id="G3_clinical_protected",
                reason="临床相关实体不得执行 {}".format(action),
                entity_id=entity.entity_id, action=action)

        # G2/G3 动作语义
        if action == ActionType.KEEP.value:
            rule_id = high_risk_rule_of(entity)
            if rule_id:
                return GuardrailDecision(
                    allowed=False, rule_id="G2_high_risk_locked",
                    reason="{} 命中高风险内容规则 {}".format(
                        entity.entity_id, rule_id),
                    entity_id=entity.entity_id, action=action)
            if self.config.is_action_allowed(entity.type, action):
                return GuardrailDecision(
                    allowed=True, rule_id="G_OK_keep",
                    reason="保留动作在该风险级别下合法",
                    entity_id=entity.entity_id, action=action)
            if (self.config.allow_fp_correction
                    and risk in (RiskClass.DIRECT.value,
                                 RiskClass.DIRECT_DATE.value)):
                return GuardrailDecision(
                    allowed=True, rule_id="G_OK_fp_correction_keep",
                    reason="未命中高风险内容规则，允许审计器纠正误报",
                    entity_id=entity.entity_id, action=action)
            return GuardrailDecision(
                allowed=False, rule_id="G2_action_not_allowed",
                reason="{} 类实体（风险级别 {}）不允许动作 {}".format(
                    entity.type, risk, action),
                entity_id=entity.entity_id, action=action)

        if not self.config.is_action_allowed(entity.type, action):
            return GuardrailDecision(
                allowed=False, rule_id="G2_action_not_allowed",
                reason="{} 类实体（风险级别 {}）不允许动作 {}".format(
                    entity.type, risk, action),
                entity_id=entity.entity_id, action=action)

        # G4 空替换只能来自 delete
        if not replacement.strip():
            if action != ActionType.DELETE.value:
                return GuardrailDecision(
                    allowed=False, rule_id="G4_empty_replacement",
                    reason="非 delete 动作产生空替换，已拒绝",
                    entity_id=entity.entity_id, action=action)
            return GuardrailDecision(
                allowed=True, rule_id="G_OK_delete",
                reason="删除动作合法", entity_id=entity.entity_id, action=action)

        # G5 替换不得与原文完全相同（伪脱敏）
        if replacement.strip() == entity.text.strip():
            return GuardrailDecision(
                allowed=False, rule_id="G6_no_op_replacement",
                reason="替换结果与原始片段相同",
                entity_id=entity.entity_id, action=action)

        # G6 替换不得包含原始敏感子串
        if (self.config.forbid_replacement_containing_source
                and _contains_source(replacement, entity.text)):
            return GuardrailDecision(
                allowed=False, rule_id="G5_replacement_leaks_source",
                reason="替换结果仍包含原始敏感片段",
                entity_id=entity.entity_id, action=action)

        # G7 掩码格式
        if action == ActionType.TYPED_MASK.value and not PLACEHOLDER_PATTERN.match(
                replacement.strip()):
            return GuardrailDecision(
                allowed=False, rule_id="G7_invalid_mask_format",
                reason="掩码占位符格式非法：{}".format(replacement[:40]),
                entity_id=entity.entity_id, action=action)

        # G8 替换长度上限（防止把整篇模型输出写入文档）
        if len(replacement) > MAX_REPLACEMENT_LENGTH:
            return GuardrailDecision(
                allowed=False, rule_id="G8_replacement_too_long",
                reason="替换长度 {} 超过上限".format(len(replacement)),
                entity_id=entity.entity_id, action=action)

        return GuardrailDecision(
            allowed=True, rule_id="G_OK", reason="通过确定性护栏",
            entity_id=entity.entity_id, action=action)

    # -- 批量筛选 -----------------------------------------------------------
    def screen(
        self,
        state: DocumentState,
        requests: Sequence[ActionRequest],
        tier: Tier,
    ) -> Tuple[List[ActionRequest], List[GuardrailDecision]]:
        approved: List[ActionRequest] = []
        blocked: List[GuardrailDecision] = []
        seen: Dict[str, str] = {}

        for request in requests:
            entity = state.entity_by_id(request.entity_id)
            if entity is None:
                blocked.append(GuardrailDecision(
                    allowed=False, rule_id="G0_unknown_entity",
                    reason="实体 {} 不在当前文档状态中".format(request.entity_id),
                    entity_id=request.entity_id, action=request.action))
                continue
            if entity.stale:
                blocked.append(GuardrailDecision(
                    allowed=False, rule_id="G0_stale_entity",
                    reason="实体 {} 偏移已失效".format(request.entity_id),
                    entity_id=request.entity_id, action=request.action))
                continue
            if entity.entity_id in seen:
                blocked.append(GuardrailDecision(
                    allowed=False, rule_id="G9_conflicting_action",
                    reason="同一轮内对实体重复提出动作（已有 {}）".format(
                        seen[entity.entity_id]),
                    entity_id=request.entity_id, action=request.action))
                continue
            decision = self.check(
                state, entity, request.action, request.replacement, tier)
            if decision.allowed:
                seen[entity.entity_id] = request.action
                approved.append(request)
            else:
                blocked.append(decision)
        return approved, blocked

    # -- 事后审计 -----------------------------------------------------------
    def residual_violations(
        self, state: DocumentState, tier: Tier
    ) -> List[Dict[str, Any]]:
        """检查最终状态是否仍有范围内的直接标识符以原文形式残留。"""
        violations: List[Dict[str, Any]] = []
        for entity in state.exposed_entities():
            risk = self.config.risk_class_of(entity.type)
            if risk not in (RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value):
                continue
            if not self.config.in_tier_scope(entity.type, tier):
                continue
            violations.append({
                "entity_id": entity.entity_id,
                "type": entity.type,
                "reason": "hard_direct_identifier_exposed",
            })
        return violations


RULE_TO_TYPE = {"R_MRN": "MRN", "R_SSN": "SSN",
                "R_EMAIL": "EMAIL", "R_PHONE": "PHONE"}


def validate_new_spans(
    state: DocumentState,
    raw_spans: Sequence[Dict[str, Any]],
    tier: Tier,
    config: PolicyConfig,
) -> Tuple[List[SensitiveEntity], List[Dict[str, Any]]]:
    """确定性校验审计器提出的新增敏感片段候选。

    只有全部校验通过的候选才会被加入实体集合；每条候选都产生一条可审计
    日志（accepted / invalid_span / overlap_rejected / duplicate_rejected /
    out_of_scope），拒绝原因可追溯到规则。
    """
    accepted: List[SensitiveEntity] = []
    log: List[Dict[str, Any]] = []

    def record(raw: Dict[str, Any], status: str, reason: str,
               start: Optional[int] = None,
               end: Optional[int] = None,
               entity_type: str = "") -> None:
        log.append({
            "text": raw.get("text", ""),
            "type": entity_type or raw.get("type", ""),
            "status": status,
            "reason": reason,
            "start": start,
            "end": end,
            "occurrence": raw.get("occurrence", 0),
            "audit_reason": raw.get("reason", ""),
            # 模型提供的偏移仅作提示，必须原样记录以便追溯
            "hint_start": raw.get("start"),
            "hint_end": raw.get("end"),
        })

    for raw in raw_spans:
        span_text = str(raw.get("text", ""))
        span_type = str(raw.get("type", "")).strip().upper()
        if not span_text or not span_type:
            record(raw, "invalid_span", "empty_text_or_type")
            continue
        if len(span_text) > config.new_span_max_len:
            record(raw, "invalid_span",
                   "too_long:{}>{}".format(len(span_text),
                                           config.new_span_max_len))
            continue
        if span_type not in config.new_span_types:
            record(raw, "invalid_span",
                   "type_not_allowed:{}".format(span_type))
            continue
        if config.risk_class_of(span_type) == RiskClass.UNKNOWN.value:
            record(raw, "invalid_span",
                   "unknown_risk_class:{}".format(span_type))
            continue

        start = raw.get("start")
        end = raw.get("end")
        hint_ignored = False
        offsets_valid = (
            isinstance(start, int) and isinstance(end, int)
            and 0 <= start < end <= len(state.text)
            and state.text[start:end] == span_text)
        if offsets_valid:
            start, end = start, end
        else:
            # 偏移仅是提示：模型常给错偏移（越界/错位）。原文精确匹配仍是硬约束，
            # 但偏移不可信时改用 occurrence 定位，而不是直接丢弃候选。
            if isinstance(start, int) or isinstance(end, int):
                hint_ignored = True
            occurrences: List[int] = []
            cursor = state.text.find(span_text)
            while cursor != -1:
                occurrences.append(cursor)
                cursor = state.text.find(span_text, cursor + 1)
            if not occurrences:
                record(raw, "invalid_span", "not_found_in_source_text")
                continue
            occurrence = int(raw.get("occurrence", 0))
            if occurrence >= len(occurrences):
                record(raw, "invalid_span",
                       "occurrence_out_of_range:{}>={}".format(
                           occurrence, len(occurrences)))
                continue
            start = occurrences[occurrence]
            end = start + len(span_text)

        # 高风险内容复核：命中规则时按规则类型升级，避免"改名绕过"
        probe = SensitiveEntity(
            entity_id="probe", type=span_type, text=span_text,
            start=start, end=end)
        rule_id = high_risk_rule_of(probe)
        if rule_id:
            span_type = RULE_TO_TYPE.get(rule_id, span_type)

        if any(not item.stale and item.start < end and item.end > start
               for item in state.entities):
            record(raw, "overlap_rejected",
                   "overlaps_existing_entity", start, end, span_type)
            continue
        if any(item.start == start and item.end == end
               for item in state.entities):
            record(raw, "duplicate_rejected",
                   "duplicate_span", start, end, span_type)
            continue
        if not config.in_tier_scope(span_type, tier):
            record(raw, "out_of_scope",
                   "type_out_of_tier_scope", start, end, span_type)
            continue

        entity = SensitiveEntity(
            entity_id="{}_aug{:03d}".format(
                state.doc_id,
                sum(1 for item in state.entities
                    if item.source == "auditor_new_span")),
            type=span_type,
            text=span_text,
            start=start,
            end=end,
            source="auditor_new_span",
            confidence=0.6,
            risk_class=config.risk_class_of(span_type),
            left_anchor=state.text[max(0, start - 20):start],
            right_anchor=state.text[end:end + 20],
        )
        accepted.append(entity)
        reason = "validated" if not rule_id else "validated_high_risk_{}".format(
            rule_id)
        if hint_ignored:
            reason += ";offset_hint_ignored"
        record(raw, "accepted", reason, start, end, span_type)
        # 后续候选需要与本轮已接受候选做重叠检查
        state.entities.append(entity)

    return accepted, log


def build_request(
    doc_state: DocumentState,
    entity: SensitiveEntity,
    action: str,
    params: Optional[Dict[str, Any]] = None,
    config: Optional[PolicyConfig] = None,
    pseudonym_map: Optional[Dict[str, str]] = None,
    date_shift_days: int = 0,
    reason: str = "",
    source: str = "",
) -> ActionRequest:
    """先执行算子得到替换文本，再交给护栏审查（护栏需要看到真实替换）。"""
    config = config or PolicyConfig()
    payload = dict(params or {})
    payload["__action__"] = action
    ctx = ops.OpContext(
        doc_id=doc_state.doc_id,
        text=doc_state.text,
        entity=entity,
        params=payload,
        config=config,
        pseudonym_map=pseudonym_map if pseudonym_map is not None else {},
        date_shift_days=date_shift_days,
    )
    output = ops.run_operator(ctx)
    note = reason
    if output.note:
        note = "{}; op_note={}".format(reason, output.note) if reason else (
            "op_note={}".format(output.note))
    return ActionRequest(
        entity_id=entity.entity_id,
        action=action,
        params=dict(params or {}),
        replacement=output.replacement,
        reason=note,
        source=source,
    )
