"""AMO-DeID 统一数据结构、字段校验与不可信载荷的安全解析。

设计约束：
1. 所有模块间传递的对象都在本文件定义，避免隐式的 dict 约定。
2. 来自外部（审计器 / 模型 / 文件）的结构化输出一律经过
   ``parse_audit_payload`` 校验；校验失败返回错误列表，绝不执行原始文本。
3. 仅使用 Python 3.8 标准库。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 版本标识：写入每条运行日志，便于复现
# ---------------------------------------------------------------------------
CONFIG_VERSION = "amo-deid-config-0.2.3"
PROMPT_VERSION = "audit-prompt-v5-compact-batched"
AUDITOR_VERSION = "llm-auditor-v4-compact-batched"
AUDIT_SCHEMA_VERSION = "audit-schema-v2-compact"
RULE_AUDITOR_VERSION = "rule-auditor-v0"
DETECTOR_VERSION = "rule-detector-v0"


# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------
class ActionType(str, Enum):
    KEEP = "keep"
    DELETE = "delete"
    TYPED_MASK = "typed_mask"
    GENERALIZE = "generalize"
    PSEUDONYMIZE = "pseudonymize"
    SEMANTIC_REPLACE = "semantic_replace"

    @classmethod
    def parse(cls, value: Any) -> "ActionType":
        if not isinstance(value, str):
            raise ValueError("action 必须是字符串，收到 {}".format(type(value).__name__))
        key = value.strip().lower()
        for item in cls:
            if item.value == key:
                return item
        raise ValueError("未知动作 '{}'".format(value))


class RiskClass(str, Enum):
    DIRECT = "direct"
    DIRECT_DATE = "direct_date"
    QUASI = "quasi"
    CLINICAL = "clinical"
    UNKNOWN = "unknown"


class Tier(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"

    @classmethod
    def parse(cls, value: Any) -> "Tier":
        if isinstance(value, Tier):
            return value
        if not isinstance(value, str):
            raise ValueError("隐私档位必须是字符串")
        key = value.strip().upper()
        for item in cls:
            if item.value == key:
                return item
        raise ValueError("未知隐私档位 '{}'".format(value))


ALL_ACTIONS: Tuple[ActionType, ...] = tuple(ActionType)


# ---------------------------------------------------------------------------
# 实体 / 文档状态
# ---------------------------------------------------------------------------
@dataclass
class SensitiveEntity:
    """一个检测到的敏感片段。

    start/end 始终相对 ``DocumentState.text`` 的**当前版本**；
    每次文本被修改后由 spans.py 统一重算，禁止跨轮盲用旧偏移。
    """

    entity_id: str
    type: str
    text: str
    start: int
    end: int
    source: str = "detector"
    confidence: float = 1.0
    risk_class: str = RiskClass.UNKNOWN.value
    left_anchor: str = ""
    right_anchor: str = ""
    handled: bool = False
    stale: bool = False
    history: List[Dict[str, Any]] = field(default_factory=list)

    def validate(self, text_length: Optional[int] = None) -> List[str]:
        errors: List[str] = []
        if not isinstance(self.entity_id, str) or not self.entity_id:
            errors.append("entity_id 必须是非空字符串")
        if not isinstance(self.type, str) or not self.type:
            errors.append("type 必须是非空字符串")
        if not isinstance(self.text, str):
            errors.append("text 必须是字符串")
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            errors.append("start/end 必须是整数")
        elif self.start < 0 or self.end < self.start:
            errors.append("非法偏移 start={} end={}".format(self.start, self.end))
        elif text_length is not None and self.end > text_length:
            errors.append("end 越界：{} > {}".format(self.end, text_length))
        if not (0.0 <= float(self.confidence) <= 1.0):
            errors.append("confidence 必须在 [0,1]")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "type": self.type,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "confidence": self.confidence,
            "risk_class": self.risk_class,
            "handled": self.handled,
            "stale": self.stale,
            "left_anchor": self.left_anchor,
            "right_anchor": self.right_anchor,
        }


@dataclass
class AppliedAction:
    action: str
    entity_id: str
    entity_type: str
    original_text: str
    replacement: str
    round_index: int
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "original_text": self.original_text,
            "replacement": self.replacement,
            "round_index": self.round_index,
            "reason": self.reason,
        }


@dataclass
class DocumentState:
    """可变的文档处理状态。"""

    doc_id: str
    text: str
    entities: List[SensitiveEntity] = field(default_factory=list)
    round_index: int = 0
    action_log: List[AppliedAction] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "DocumentState":
        return DocumentState(
            doc_id=self.doc_id,
            text=self.text,
            entities=[
                SensitiveEntity(
                    entity_id=e.entity_id,
                    type=e.type,
                    text=e.text,
                    start=e.start,
                    end=e.end,
                    source=e.source,
                    confidence=e.confidence,
                    risk_class=e.risk_class,
                    left_anchor=e.left_anchor,
                    right_anchor=e.right_anchor,
                    handled=e.handled,
                    stale=e.stale,
                    history=[dict(h) for h in e.history],
                )
                for e in self.entities
            ],
            round_index=self.round_index,
            action_log=list(self.action_log),
            metadata=dict(self.metadata),
        )

    def entity_by_id(self, entity_id: str) -> Optional[SensitiveEntity]:
        for entity in self.entities:
            if entity.entity_id == entity_id:
                return entity
        return None

    def exposed_entities(self) -> List[SensitiveEntity]:
        """仍以原始表面形式出现在当前文本中的实体。"""
        result = []
        for entity in self.entities:
            if entity.stale or entity.handled:
                continue
            if self.text[entity.start:entity.end] == entity.text:
                result.append(entity)
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "round_index": self.round_index,
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "action_log": [a.to_dict() for a in self.action_log],
        }


# ---------------------------------------------------------------------------
# 审计结果（结构化，必须可校验）
# ---------------------------------------------------------------------------
@dataclass
class AuditSuggestion:
    entity_id: str
    action: str
    entity_type: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    confidence: float = 0.5
    evidence: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "action": self.action,
            "entity_type": self.entity_type,
            "params": dict(self.params),
            "rationale": self.rationale,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }


@dataclass
class AuditIssue:
    category: str          # residual_direct / quasi_risk / hard_negative / clinical_loss
    entity_id: str = ""
    evidence: str = ""
    severity: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "entity_id": self.entity_id,
            "evidence": self.evidence,
            "severity": self.severity,
        }


@dataclass
class AuditResult:
    round_index: int
    issues: List[AuditIssue] = field(default_factory=list)
    suggestions: List[AuditSuggestion] = field(default_factory=list)
    # 审计器提出的新增敏感片段候选（尚未经过确定性校验，不是检测器输出）
    new_spans: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.5
    source: str = "unknown"
    audit_id: str = ""
    parse_warnings: List[str] = field(default_factory=list)
    trace_hash: str = ""
    # 分批审计诊断（v2 compact-batched）
    batch_count: int = 0
    batch_indices: List[int] = field(default_factory=list)
    retry_count: int = 0
    truncated_responses: int = 0
    merge_conflicts: List[str] = field(default_factory=list)
    merge_duplicates: int = 0
    offset_adjustments: int = 0

    def issues_of(self, category: str) -> List[AuditIssue]:
        return [i for i in self.issues if i.category == category]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_index": self.round_index,
            "source": self.source,
            "audit_id": self.audit_id,
            "confidence": self.confidence,
            "issues": [i.to_dict() for i in self.issues],
            "suggestions": [s.to_dict() for s in self.suggestions],
            "parse_warnings": list(self.parse_warnings),
            "batch_count": self.batch_count,
            "batch_indices": list(self.batch_indices),
            "retry_count": self.retry_count,
            "truncated_responses": self.truncated_responses,
            "merge_conflicts": list(self.merge_conflicts),
            "merge_duplicates": self.merge_duplicates,
            "offset_adjustments": self.offset_adjustments,
        }


ISSUE_CATEGORIES = {
    "residual_direct",
    "quasi_risk",
    "hard_negative",
    "clinical_loss",
}


def _require_str(payload: Dict[str, Any], key: str, errors: List[str],
                 allow_empty: bool = False) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        errors.append("字段 {} 必须是字符串".format(key))
        return ""
    if not allow_empty and not value.strip():
        errors.append("字段 {} 不能为空".format(key))
        return ""
    return value


def _coerce_confidence(value: Any, default: float, errors: List[str],
                       label: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append("{} 必须是数值".format(label))
        return default
    number = float(value)
    if number < 0.0:
        errors.append("{} 小于 0，已截断".format(label))
        return 0.0
    if number > 1.0:
        errors.append("{} 大于 1，已截断".format(label))
        return 1.0
    return number


def is_compact_audit_payload(payload: Any) -> bool:
    """判断是否为 v2 紧凑审计载荷（短键 s/i/n/b）。"""
    return isinstance(payload, dict) and (
        "s" in payload or "i" in payload or "n" in payload or "b" in payload)


def _normalize_compact_payload(
    payload: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str]]:
    """把 v2 紧凑载荷映射为内部校验器使用的规范字段。

    紧凑载荷字段：doc_id, b, s(suggestions), i(issues), n(new_spans),
    aid(audit_id 可选), conf(confidence 可选)。每个建议只用 id/a/c/r/p；
    问题只用 cat/id/sev/r；新增片段只用 t/y/o（不接受原文全文或长理由）。
    """
    errors: List[str] = []
    doc_id = payload.get("doc_id")
    batch_index = payload.get("b")
    if doc_id is not None and not isinstance(doc_id, str):
        errors.append("compact.doc_id 必须是字符串")
    if batch_index is not None and (
            isinstance(batch_index, bool) or not isinstance(batch_index, int)
            or batch_index < 0):
        errors.append("compact.b 必须是非负整数")

    raw_s = payload.get("s")
    if not isinstance(raw_s, list):
        errors.append("compact.s 必须是列表")
        raw_s = []
    suggestions = []
    for index, item in enumerate(raw_s):
        if not isinstance(item, dict):
            errors.append("compact.s[{}] 不是对象".format(index))
            continue
        entity_id = item.get("id")
        action = item.get("a")
        if not isinstance(entity_id, str) or not entity_id.strip():
            errors.append("compact.s[{}].id 必须是非空字符串".format(index))
            continue
        if not isinstance(action, str) or not action.strip():
            errors.append("compact.s[{}].a 必须是非空字符串".format(index))
            continue
        rationale = item.get("r", "")
        if rationale is None:
            rationale = ""
        if not isinstance(rationale, str):
            errors.append("compact.s[{}].r 必须是字符串".format(index))
            rationale = ""
        params = item.get("p", {})
        if not isinstance(params, dict):
            errors.append("compact.s[{}].p 必须是对象".format(index))
            params = {}
        suggestions.append({
            "entity_id": entity_id,
            "action": action,
            "params": params,
            "rationale": rationale[:64],
            "confidence": item.get("c", 0.5),
        })

    raw_i = payload.get("i", [])
    if not isinstance(raw_i, list):
        errors.append("compact.i 必须是列表")
        raw_i = []
    issues = []
    for index, item in enumerate(raw_i):
        if not isinstance(item, dict):
            errors.append("compact.i[{}] 不是对象".format(index))
            continue
        category = item.get("cat")
        if not isinstance(category, str):
            errors.append("compact.i[{}].cat 必须是字符串".format(index))
            continue
        entity_id = item.get("id", "")
        if not isinstance(entity_id, str):
            errors.append("compact.i[{}].id 必须是字符串".format(index))
            continue
        evidence = item.get("r", "")
        if evidence is None:
            evidence = ""
        if not isinstance(evidence, str):
            errors.append("compact.i[{}].r 必须是字符串".format(index))
            evidence = ""
        issues.append({
            "category": category,
            "entity_id": entity_id,
            "evidence": evidence[:64],
            "severity": item.get("sev", 0.5),
        })

    raw_n = payload.get("n", [])
    if not isinstance(raw_n, list):
        errors.append("compact.n 必须是列表")
        raw_n = []
    new_spans = []
    for index, item in enumerate(raw_n):
        if not isinstance(item, dict):
            errors.append("compact.n[{}] 不是对象".format(index))
            continue
        span_text = item.get("t")
        span_type = item.get("y")
        if not isinstance(span_text, str) or not span_text.strip():
            errors.append("compact.n[{}].t 必须是非空字符串".format(index))
            continue
        if not isinstance(span_type, str) or not span_type.strip():
            errors.append("compact.n[{}].y 必须是非空字符串".format(index))
            continue
        new_spans.append({
            "text": span_text,
            "type": span_type,
            "occurrence": item.get("o", 0),
            "reason": "",
            "start": item.get("start"),
            "end": item.get("end"),
        })

    audit_id = payload.get("aid", "")
    if not isinstance(audit_id, str):
        errors.append("compact.aid 必须是字符串")
        audit_id = ""
    if not audit_id:
        audit_id = "{}_b{}".format(doc_id or "", batch_index if isinstance(
            batch_index, int) else 0)
    normalized = {
        "audit_id": audit_id,
        "confidence": payload.get("conf", 0.5),
        "issues": issues,
        "suggestions": suggestions,
        "new_spans": new_spans,
    }
    return normalized, errors


def parse_audit_payload(
    payload: Any,
    round_index: int = 0,
    known_entities: Optional[Dict[str, SensitiveEntity]] = None,
    source: str = "llm",
) -> Tuple[Optional[AuditResult], List[str]]:
    """校验并转换审计器的结构化输出。

    返回 ``(AuditResult 或 None, 错误列表)``。
    顶层结构非法时返回 ``(None, errors)``，由调用方安全停止本轮。
    单条建议非法时仅丢弃该条建议并记录错误，其余建议保留。
    """
    errors: List[str] = []
    if not isinstance(payload, dict):
        return None, ["审计载荷必须是 JSON 对象，收到 {}".format(type(payload).__name__)]
    if is_compact_audit_payload(payload):
        payload, compact_errors = _normalize_compact_payload(payload)
        errors.extend(compact_errors)

    raw_suggestions = payload.get("suggestions", [])
    if not isinstance(raw_suggestions, list):
        return None, ["suggestions 必须是列表"]

    issues: List[AuditIssue] = []
    raw_issues = payload.get("issues", [])
    if not isinstance(raw_issues, list):
        errors.append("issues 必须是列表，已忽略")
        raw_issues = []
    for index, raw_issue in enumerate(raw_issues):
        if not isinstance(raw_issue, dict):
            errors.append("issues[{}] 不是对象".format(index))
            continue
        category = raw_issue.get("category")
        if category not in ISSUE_CATEGORIES:
            errors.append("issues[{}] 未知类别 '{}'".format(index, category))
            continue
        issues.append(
            AuditIssue(
                category=category,
                entity_id=raw_issue.get("entity_id", "")
                if isinstance(raw_issue.get("entity_id", ""), str) else "",
                evidence=raw_issue.get("evidence", "")
                if isinstance(raw_issue.get("evidence", ""), str) else "",
                severity=_coerce_confidence(
                    raw_issue.get("severity"), 0.5, errors,
                    "issues[{}].severity".format(index)),
            )
        )

    suggestions: List[AuditSuggestion] = []
    seen: Dict[Tuple[str, str], int] = {}
    for index, raw in enumerate(raw_suggestions):
        local_errors: List[str] = []
        if not isinstance(raw, dict):
            errors.append("suggestions[{}] 不是对象".format(index))
            continue

        entity_id = _require_str(raw, "entity_id", local_errors)
        raw_action = _require_str(raw, "action", local_errors)
        action = ""
        if raw_action:
            try:
                action = ActionType.parse(raw_action).value
            except ValueError as exc:
                local_errors.append(str(exc))

        if known_entities is not None and entity_id:
            if entity_id not in known_entities:
                local_errors.append(
                    "entity_id '{}' 不在当前文档实体表中".format(entity_id))

        params = raw.get("params", {})
        if not isinstance(params, dict):
            local_errors.append("params 必须是对象")
            params = {}
        for key in params:
            if not isinstance(key, str):
                local_errors.append("params 的键必须是字符串")
                params = {}
                break

        entity_type = raw.get("entity_type", "")
        if not isinstance(entity_type, str):
            local_errors.append("entity_type 必须是字符串")
            entity_type = ""
        if entity_type and known_entities is not None and entity_id:
            target = known_entities.get(entity_id)
            if target is not None and target.type != entity_type:
                local_errors.append(
                    "entity_type 与实体表不一致：'{}' != '{}'".format(
                        entity_type, target.type))

        rationale = raw.get("rationale", "")
        if not isinstance(rationale, str):
            local_errors.append("rationale 必须是字符串")
            rationale = ""
        evidence = raw.get("evidence", "")
        if not isinstance(evidence, str):
            local_errors.append("evidence 必须是字符串")
            evidence = ""

        if local_errors:
            errors.extend(
                "suggestions[{}]: {}".format(index, message)
                for message in local_errors)
            continue

        confidence = _coerce_confidence(
            raw.get("confidence"), 0.5, errors,
            "suggestions[{}].confidence".format(index))

        key = (entity_id, action)
        if key in seen:
            errors.append(
                "suggestions[{}]: 与 suggestions[{}] 重复（同一实体同一动作）".format(
                    index, seen[key]))
            continue
        seen[key] = index

        suggestions.append(
            AuditSuggestion(
                entity_id=entity_id,
                action=action,
                entity_type=entity_type,
                params=dict(params),
                rationale=rationale[:500],
                confidence=confidence,
                evidence=evidence[:300],
            )
        )

    audit_id = payload.get("audit_id", "")
    if not isinstance(audit_id, str):
        errors.append("audit_id 必须是字符串")
        audit_id = ""

    # 新增敏感片段候选：只做结构校验，位置/重叠/类型白名单由确定性护栏复核
    new_spans: List[Dict[str, Any]] = []
    raw_spans = payload.get("new_spans", [])
    if not isinstance(raw_spans, list):
        errors.append("new_spans 必须是列表")
        raw_spans = []
    for index, raw_span in enumerate(raw_spans):
        if not isinstance(raw_span, dict):
            errors.append("new_spans[{}] 不是对象".format(index))
            continue
        span_text = raw_span.get("text")
        span_type = raw_span.get("type")
        if not isinstance(span_text, str) or not span_text.strip():
            errors.append("new_spans[{}].text 必须是非空字符串".format(index))
            continue
        if not isinstance(span_type, str) or not span_type.strip():
            errors.append("new_spans[{}].type 必须是非空字符串".format(index))
            continue
        start = raw_span.get("start")
        end = raw_span.get("end")
        occurrence = raw_span.get("occurrence", 0)
        if start is not None and not isinstance(start, int):
            errors.append("new_spans[{}].start 必须是整数".format(index))
            continue
        if end is not None and not isinstance(end, int):
            errors.append("new_spans[{}].end 必须是整数".format(index))
            continue
        if not isinstance(occurrence, int) or occurrence < 0:
            errors.append(
                "new_spans[{}].occurrence 必须是非负整数".format(index))
            continue
        reason = raw_span.get("reason", "")
        new_spans.append({
            "text": span_text,
            "type": span_type.strip().upper(),
            "start": start,
            "end": end,
            "occurrence": occurrence,
            "reason": reason if isinstance(reason, str) else "",
        })

    confidence = _coerce_confidence(payload.get("confidence"), 0.5, errors,
                                    "confidence")

    result = AuditResult(
        round_index=round_index,
        issues=issues,
        suggestions=suggestions,
        new_spans=new_spans,
        confidence=confidence,
        source=source,
        audit_id=audit_id,
        parse_warnings=list(errors),
    )
    if not suggestions and errors and not issues:
        # 顶层可解析但没有任何可用建议：调用方据此安全停止。
        return result, errors
    return result, errors


# ---------------------------------------------------------------------------
# 护栏 / 轮次 / 运行结果
# ---------------------------------------------------------------------------
@dataclass
class GuardrailDecision:
    allowed: bool
    rule_id: str
    reason: str
    entity_id: str
    action: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "entity_id": self.entity_id,
            "action": self.action,
        }


@dataclass
class RoundRecord:
    round_index: int
    planned_actions: int = 0
    applied_actions: int = 0
    blocked_actions: List[GuardrailDecision] = field(default_factory=list)
    audit_suggestions: List[Dict[str, Any]] = field(default_factory=list)
    audit_issues: List[Dict[str, Any]] = field(default_factory=list)
    new_span_log: List[Dict[str, Any]] = field(default_factory=list)
    exposed_before: int = 0
    exposed_after: int = 0
    llm_calls: int = 0
    audit_id: str = ""
    audit_trace_hash: str = ""
    audit_batch_count: int = 0
    audit_retry_count: int = 0
    audit_truncated_responses: int = 0
    audit_merge_conflicts: int = 0
    stop_reason: str = ""
    latency_ms: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_index": self.round_index,
            "planned_actions": self.planned_actions,
            "applied_actions": self.applied_actions,
            "blocked_actions": [b.to_dict() for b in self.blocked_actions],
            "audit_suggestions": list(self.audit_suggestions),
            "audit_issues": list(self.audit_issues),
            "new_span_log": list(self.new_span_log),
            "exposed_before": self.exposed_before,
            "exposed_after": self.exposed_after,
            "llm_calls": self.llm_calls,
            "audit_id": self.audit_id,
            "audit_trace_hash": self.audit_trace_hash,
            "audit_batch_count": self.audit_batch_count,
            "audit_retry_count": self.audit_retry_count,
            "audit_truncated_responses": self.audit_truncated_responses,
            "audit_merge_conflicts": self.audit_merge_conflicts,
            "stop_reason": self.stop_reason,
            "latency_ms": round(self.latency_ms, 3),
            "errors": list(self.errors),
        }


@dataclass
class DocRunResult:
    doc_id: str
    method: str
    split: str
    tier: str
    text_in: str
    text_out: str
    seed: int
    config_version: str = CONFIG_VERSION
    prompt_version: str = PROMPT_VERSION
    detector_version: str = DETECTOR_VERSION
    auditor_version: str = AUDITOR_VERSION
    rounds: List[RoundRecord] = field(default_factory=list)
    action_log: List[AppliedAction] = field(default_factory=list)
    llm_calls: int = 0
    latency_ms: float = 0.0
    status: str = "ok"
    error: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "method": self.method,
            "split": self.split,
            "tier": self.tier,
            "seed": self.seed,
            "config_version": self.config_version,
            "prompt_version": self.prompt_version,
            "detector_version": self.detector_version,
            "auditor_version": self.auditor_version,
            "rounds": [r.to_dict() for r in self.rounds],
            "action_log": [a.to_dict() for a in self.action_log],
            "llm_calls": self.llm_calls,
            "latency_ms": round(self.latency_ms, 3),
            "status": self.status,
            "error": self.error,
            "metrics": dict(self.metrics),
            "text_in": self.text_in,
            "text_out": self.text_out,
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """不含原文的日志版本，用于可公开分享的运行记录。"""
        record = self.to_dict()
        record.pop("text_in", None)
        record.pop("text_out", None)
        return record


def dumps(record: Dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True)
