"""结构化审计器接口。

原则：
1. 审计器只输出**结构化审计结果**（问题类别 + 建议动作 + 理由 + 置信），
   不允许自由重写全文；
2. 任何审计输出都必须经过 ``parse_audit_payload`` 校验、实体对齐与护栏审查；
3. 审计调用计入预算；预算耗尽或解析失败时安全停止并保留当前状态。

本文件同时提供：
- ``RuleAuditor``：确定性"审计替身"，用于打通链路与测试序贯逻辑，
  **不能**作为 AMO-DeID 有效的证据来源；
- ``build_audit_prompt``：供后续真实 LLM 审计使用的提示词构造函数（当前未调用）。
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import lexicon
from .config import PolicyConfig
from .schema import (
    AUDIT_SCHEMA_VERSION,
    AUDITOR_VERSION,
    PROMPT_VERSION,
    ActionType,
    AuditResult,
    DocumentState,
    RiskClass,
    Tier,
    is_compact_audit_payload,
    parse_audit_payload,
)

AUDIT_SCHEMA_HINT = """{
  "doc_id": "stable document id",
  "b": 0,
  "s": [{"id": "entity_id", "a": "action", "c": 0.8, "r": "short code"}],
  "i": [{"cat": "residual_direct|quasi_risk|hard_negative|clinical_loss",
         "id": "entity_id", "sev": 0.8, "r": "short code"}],
  "n": [{"t": "exact short substring", "y": "TYPE", "o": 0}]
}"""


class BudgetExceeded(RuntimeError):
    """模型调用预算耗尽。"""


class AuditError(RuntimeError):
    """审计调用或解析不可恢复失败。"""


@dataclass
class Budget:
    max_calls: int
    calls: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.calls)

    def consume(self, amount: int = 1) -> None:
        if self.calls + amount > self.max_calls:
            raise BudgetExceeded(
                "调用预算不足：已用 {} / 上限 {}".format(
                    self.calls, self.max_calls))
        self.calls += amount


class BaseAuditor:
    version: str = AUDITOR_VERSION
    prompt_version: str = PROMPT_VERSION
    source: str = "base"

    def audit(
        self,
        state: DocumentState,
        tier: Tier,
        round_index: int,
        config: PolicyConfig,
    ) -> AuditResult:
        raise NotImplementedError


class RuleAuditor(BaseAuditor):
    """确定性审计替身：用词表与启发式模拟结构化审计输出。

    关键点：输出同样走 ``parse_audit_payload`` 校验，因此可以验证
    模式校验、实体对齐、非法动作拦截等整条链路。
    """

    version = "rule-auditor-v0"
    prompt_version = "no-prompt"
    source = "rule_auditor"

    def __init__(self, first_round_confidence: float = 0.8) -> None:
        self.first_round_confidence = first_round_confidence

    def _threshold(self, round_index: int) -> float:
        # 第 0 轮只处理高置信度明显泄露，后续轮处理剩余项：模拟序贯修正
        if round_index <= 0:
            return self.first_round_confidence
        return 0.0

    def build_payload(
        self, state: DocumentState, tier: Tier, round_index: int,
        config: PolicyConfig,
    ) -> Dict[str, Any]:
        threshold = self._threshold(round_index)
        hard_negative_terms = {
            phrase.lower() for phrase in lexicon.HARD_NEGATIVE_PHRASES}
        clinical_terms = {
            term.lower()
            for terms in lexicon.CLINICAL_LEXICON.values() for term in terms}
        issues: List[Dict[str, Any]] = []
        suggestions: List[Dict[str, Any]] = []

        for entity in state.exposed_entities():
            if not config.in_tier_scope(entity.type, tier):
                continue
            risk = config.risk_class_of(entity.type)
            if entity.confidence < threshold:
                continue

            if entity.text.lower() in clinical_terms:
                # 临床要素被误判为 PHI：建议保留，避免过度脱敏
                issues.append({
                    "category": "clinical_loss",
                    "entity_id": entity.entity_id,
                    "evidence": "表面形式命中临床概念词表",
                    "severity": 0.8,
                })
                suggestions.append({
                    "entity_id": entity.entity_id,
                    "entity_type": entity.type,
                    "action": ActionType.KEEP.value,
                    "params": {},
                    "rationale": "疑似临床要素，建议保留以维持下游任务效用",
                    "confidence": 0.7,
                })
                continue

            if entity.text.lower() in hard_negative_terms:
                # 模拟困难负样本误判：建议 keep（对直接标识符将被护栏拦截）
                issues.append({
                    "category": "hard_negative",
                    "entity_id": entity.entity_id,
                    "evidence": "表面形式命中临床/非 PHI 词表",
                    "severity": 0.7,
                })
                suggestions.append({
                    "entity_id": entity.entity_id,
                    "entity_type": entity.type,
                    "action": ActionType.KEEP.value,
                    "params": {},
                    "rationale": "疑似困难负样本，建议保留",
                    "confidence": 0.6,
                })
                continue

            if risk in (RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value):
                issues.append({
                    "category": "residual_direct",
                    "entity_id": entity.entity_id,
                    "evidence": "直接标识符仍以原文形式出现",
                    "severity": 0.9,
                })
            elif risk == RiskClass.QUASI.value:
                issues.append({
                    "category": "quasi_risk",
                    "entity_id": entity.entity_id,
                    "evidence": "准标识符粒度仍过细",
                    "severity": 0.5,
                })
            else:
                continue

            action = config.preferred_for(entity.type)
            suggestions.append({
                "entity_id": entity.entity_id,
                "entity_type": entity.type,
                "action": action,
                "params": {},
                "rationale": "降低残余风险，同时保持临床可读性",
                "confidence": 0.8,
            })

        return {
            "audit_id": "{}_r{}".format(state.doc_id, round_index),
            "confidence": 0.8,
            "issues": issues,
            "suggestions": suggestions,
        }

    def audit(
        self,
        state: DocumentState,
        tier: Tier,
        round_index: int,
        config: PolicyConfig,
    ) -> AuditResult:
        payload = self.build_payload(state, tier, round_index, config)
        known = {entity.entity_id: entity for entity in state.entities}
        result, errors = parse_audit_payload(
            payload, round_index=round_index, known_entities=known,
            source=self.source)
        if result is None:
            raise AuditError(
                "审计输出无法解析：{}".format("; ".join(errors)))
        result.parse_warnings.extend(errors)
        return result


class FailingAuditor(BaseAuditor):
    """注入故障的审计器，用于测试安全停止与回退。"""

    version = "failing-auditor-v0"
    source = "failing_auditor"

    def audit(self, state, tier, round_index, config) -> AuditResult:
        raise AuditError("模拟审计器故障")


class LLMAuditor(BaseAuditor):
    """真实 LLM 审计器：只接收预测检测实体与文本，不接收任何金标准。

    v4 compact-batched：
    - 输入按实体分批（默认每批 30 个，保持所有实体与稳定 entity_id 覆盖）；
    - 输出使用紧凑字段与短理由编码，禁止复述原文或长解释；
    - 每批显式携带 doc_id / b（批次序号）；合并时检查冲突、重复与偏移；
    - 输出长度上限触发截断时，先做一次紧凑重试；仍失败则安全停止，
      绝不把截断 JSON 当作有效审计。
    """

    def __init__(self, client, prompt_version: str = PROMPT_VERSION,
                 trace_store: Optional[AuditTraceStore] = None) -> None:
        self.client = client
        self.version = AUDITOR_VERSION
        self.prompt_version = prompt_version
        self.schema_version = AUDIT_SCHEMA_VERSION
        self.source = "llm:{}".format(getattr(client, "model", "unknown"))
        self.trace_store = trace_store
        self.trace_reused = 0
        self._last_latency_ms = 0.0

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    def _call_chat_json(self, messages, max_tokens: int):
        chat = self.client.chat_json
        supports_max_tokens = False
        try:
            signature = inspect.signature(chat)
            supports_max_tokens = (
                "max_tokens" in signature.parameters or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in signature.parameters.values()))
        except (TypeError, ValueError):
            supports_max_tokens = False
        if supports_max_tokens:
            return chat(messages, max_tokens=max_tokens)
        return chat(messages)

    @staticmethod
    def _validate_batch_metadata(payload, doc_id: str,
                                 batch_index: int) -> str:
        if not is_compact_audit_payload(payload):
            return ""
        if not isinstance(payload, dict):
            return "compact payload 不是对象"
        if payload.get("doc_id") != doc_id:
            return "doc_id 不匹配：{!r}".format(payload.get("doc_id"))
        batch_value = payload.get("b")
        if isinstance(batch_value, bool) or batch_value != batch_index:
            return "batch 序号不匹配：{!r} != {}".format(
                batch_value, batch_index)
        return ""

    def _parse_batch_payload(self, payload, state, known, round_index,
                             batch_index):
        result, errors = parse_audit_payload(
            payload, round_index=round_index, known_entities=known,
            source=self.source)
        if result is None:
            raise AuditError(
                "审计输出结构非法[batch {}]：{}".format(
                    batch_index, "; ".join(errors[:3])))
        result.parse_warnings.extend(errors)
        if is_compact_audit_payload(payload):
            valid_issues = []
            for issue in result.issues:
                if issue.entity_id not in known:
                    result.parse_warnings.append(
                        "issues.entity_id 不在当前批次实体表：{}".format(
                            issue.entity_id))
                    continue
                valid_issues.append(issue)
            result.issues = valid_issues
        return result

    def _audit_batch(self, state, tier, round_index, config,
                     batch_index: int, batch_total: int,
                     batch_entities) -> AuditResult:
        from .llm_client import BudgetExceeded as ClientBudgetExceeded
        from .llm_client import LLMError

        known = {entity.entity_id: entity for entity in batch_entities}
        retries = 0
        truncated = 0
        cached = (self.trace_store.get(
            state.doc_id, round_index, batch_index=batch_index)
            if self.trace_store is not None else None)
        if cached is not None:
            payload = cached["payload"]
            trace_hash = cached["trace_hash"]
            self.trace_reused += 1
            metadata_error = self._validate_batch_metadata(
                payload, state.doc_id, batch_index)
            if metadata_error:
                raise AuditError(
                    "缓存审计批次元数据非法[batch {}]：{}".format(
                        batch_index, metadata_error))
            result = self._parse_batch_payload(
                payload, state, known, round_index, batch_index)
            result.trace_hash = trace_hash
            return result

        max_attempts = 1 + max(
            0, int(getattr(config, "audit_compact_retries", 1)))
        max_tokens = int(getattr(config, "audit_batch_max_tokens", 2048))
        payload = None
        last_error = ""
        for attempt in range(max_attempts):
            messages = build_audit_prompt(
                state, tier, config, batch_entities=batch_entities,
                batch_index=batch_index, batch_total=batch_total,
                allow_new_spans=(batch_index == 0),
                compact_retry=(attempt > 0))
            old_context = getattr(self.client, "context", None)
            try:
                self.client.context = {
                    "doc_id": state.doc_id,
                    "round_index": round_index,
                    "batch_index": batch_index,
                    "batch_total": batch_total,
                    "attempt": attempt,
                    "batch_entity_count": len(batch_entities),
                    "auditor_version": self.version,
                    "prompt_version": self.prompt_version,
                    "schema_version": self.schema_version,
                }
            except Exception:
                old_context = None
            try:
                payload = self._call_chat_json(messages, max_tokens)
            except ClientBudgetExceeded as exc:
                raise BudgetExceeded(str(exc)) from None
            except LLMError as exc:
                last_error = str(exc)
                entries = getattr(self.client, "call_log", None) or []
                error_type = (entries[-1].get("error_type", "")
                              if entries else "")
                if error_type == "output_truncated":
                    truncated += 1
                retryable = error_type in (
                    "output_truncated", "output_json_decode",
                    "output_json_not_object")
                if retryable and attempt + 1 < max_attempts:
                    retries += 1
                    continue
                raise AuditError(
                    "LLM 调用失败[batch {}/{}]：{}".format(
                        batch_index, batch_total, exc)) from None
            except Exception as exc:  # 审计器任何异常都不得中断安全状态
                raise AuditError(
                    "审计调用异常[batch {}]：{}: {}".format(
                        batch_index, type(exc).__name__, exc)) from None
            finally:
                try:
                    self.client.context = old_context or {}
                except Exception:
                    pass
                self._last_latency_ms = getattr(
                    self.client, "last_latency_ms", 0.0)

            metadata_error = self._validate_batch_metadata(
                payload, state.doc_id, batch_index)
            if metadata_error:
                last_error = metadata_error
                if attempt + 1 < max_attempts:
                    retries += 1
                    continue
                raise AuditError(
                    "审计批次元数据非法[batch {}]：{}".format(
                        batch_index, metadata_error))
            try:
                result = self._parse_batch_payload(
                    payload, state, known, round_index, batch_index)
            except AuditError as exc:
                last_error = str(exc)
                if attempt + 1 < max_attempts:
                    retries += 1
                    continue
                raise
            trace_hash = (self.trace_store.put(
                state.doc_id, round_index, payload, source=self.source,
                batch_index=batch_index, batch_total=batch_total)
                if self.trace_store is not None else "")
            result.trace_hash = trace_hash
            result.retry_count = retries
            result.truncated_responses = truncated
            result.batch_count = 1
            result.batch_indices = [batch_index]
            return result

        raise AuditError(
            "审计批次失败[batch {}]：{}".format(batch_index, last_error))

    @staticmethod
    def _merge_batch_results(results: List[AuditResult],
                             state: DocumentState) -> AuditResult:
        suggestions_by_entity: Dict[str, Any] = {}
        conflicted_entities = set()
        conflicts: List[str] = []
        duplicates = 0
        for result in results:
            for suggestion in result.suggestions:
                entity_id = suggestion.entity_id
                if entity_id in conflicted_entities:
                    continue
                existing = suggestions_by_entity.get(entity_id)
                if existing is None:
                    suggestions_by_entity[entity_id] = suggestion
                elif existing.action == suggestion.action:
                    duplicates += 1
                else:
                    conflicts.append(
                        "suggestion_conflict:{}:{}!={}".format(
                            entity_id, existing.action, suggestion.action))
                    del suggestions_by_entity[entity_id]
                    conflicted_entities.add(entity_id)

        issues = []
        seen_issues = set()
        for result in results:
            for issue in result.issues:
                key = (issue.category, issue.entity_id, issue.evidence,
                       issue.severity)
                if key in seen_issues:
                    duplicates += 1
                    continue
                seen_issues.add(key)
                issues.append(issue)

        new_spans: List[Dict[str, Any]] = []
        seen_spans = set()
        span_occurrence_types: Dict[Any, str] = {}
        offset_adjustments = 0
        for result in results:
            for raw in result.new_spans:
                text = str(raw.get("text", ""))
                span_type = str(raw.get("type", ""))
                occurrence = raw.get("occurrence", 0)
                key = (text, span_type, occurrence)
                if key in seen_spans:
                    duplicates += 1
                    continue
                occurrence_key = (text, occurrence)
                if occurrence_key in span_occurrence_types and \
                        span_occurrence_types[occurrence_key] != span_type:
                    conflicts.append(
                        "new_span_type_conflict:{}!={}".format(
                            span_occurrence_types[occurrence_key], span_type))
                    continue
                span_occurrence_types[occurrence_key] = span_type
                seen_spans.add(key)
                item = dict(raw)
                start = item.get("start")
                end = item.get("end")
                if start is not None or end is not None:
                    offsets_valid = (
                        isinstance(start, int) and isinstance(end, int)
                        and 0 <= start < end <= len(state.text)
                        and state.text[start:end] == text)
                    if not offsets_valid:
                        item["start"] = None
                        item["end"] = None
                        offset_adjustments += 1
                new_spans.append(item)

        warnings: List[str] = []
        for result in results:
            warnings.extend(result.parse_warnings)
        for conflict in conflicts:
            warnings.append("merge_conflict:" + conflict)
        if offset_adjustments:
            warnings.append(
                "merge_offset_adjusted:{}".format(offset_adjustments))
        average_confidence = (
            sum(result.confidence for result in results) / len(results)
            if results else 0.5)
        merged = AuditResult(
            round_index=results[0].round_index if results else 0,
            issues=issues,
            suggestions=list(suggestions_by_entity.values()),
            new_spans=new_spans,
            confidence=average_confidence,
            source=results[0].source if results else "llm",
            audit_id=results[0].audit_id if results else "",
            parse_warnings=warnings,
            batch_count=len(results),
            batch_indices=list(range(len(results))),
            retry_count=sum(r.retry_count for r in results),
            truncated_responses=sum(r.truncated_responses for r in results),
            merge_conflicts=conflicts,
            merge_duplicates=duplicates,
            offset_adjustments=offset_adjustments,
        )
        return merged

    def audit(self, state, tier, round_index, config) -> AuditResult:
        entities = list(state.entities)
        batch_size = max(
            1, int(getattr(config, "audit_batch_size", 30)))
        if not entities:
            return AuditResult(
                round_index=round_index, confidence=0.5, source=self.source,
                audit_id="{}_r{}_empty".format(state.doc_id, round_index))
        batches = [
            entities[index:index + batch_size]
            for index in range(0, len(entities), batch_size)]
        results: List[AuditResult] = []
        batch_hashes: List[str] = []
        for batch_index, batch_entities in enumerate(batches):
            result = self._audit_batch(
                state, tier, round_index, config, batch_index, len(batches),
                batch_entities)
            results.append(result)
            if result.trace_hash:
                batch_hashes.append(result.trace_hash)
        merged = self._merge_batch_results(results, state)
        merged.audit_id = "{}_r{}_b{}".format(
            state.doc_id, round_index, len(batches))
        if self.trace_store is not None and batch_hashes:
            merged.trace_hash = AuditTraceStore.combined_hash(batch_hashes)
        return merged


class AuditTraceStore:
    """共享审计轨迹：同一文档同一轮同一批次只生成/读取一份原始响应。

    v2 支持批次：键为 doc_id|round_index|b<batch_index>；C/D 复用完全相同的
    批次原始响应与批次顺序，合并后的 trace_hash 由各批哈希组合得到。
    """

    version = "audit-trace-v2-batched"

    def __init__(self, path: str = "") -> None:
        self.path = path
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.written = 0
        self.reused = 0
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    batch_index = record.get("batch_index")
                    self._cache[self._key(
                        record["doc_id"], int(record["round_index"]),
                        batch_index)] = record

    @staticmethod
    def _key(doc_id: str, round_index: int,
             batch_index: Optional[int] = None) -> str:
        if batch_index is None:
            return "{}|{}".format(doc_id, round_index)
        return "{}|{}|b{}".format(doc_id, round_index, batch_index)

    @staticmethod
    def payload_hash(payload: Any) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def combined_hash(hashes: List[str]) -> str:
        blob = "|".join(hashes)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def get(self, doc_id: str, round_index: int,
            batch_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        record = self._cache.get(
            self._key(doc_id, round_index, batch_index))
        if record is not None:
            self.reused += 1
        return record

    def put(self, doc_id: str, round_index: int, payload: Any,
            source: str = "", batch_index: Optional[int] = None,
            batch_total: Optional[int] = None) -> str:
        digest = self.payload_hash(payload)
        record = {
            "doc_id": doc_id, "round_index": round_index,
            "batch_index": batch_index, "batch_total": batch_total,
            "trace_hash": digest, "payload": payload, "source": source,
            "trace_version": self.version,
        }
        self._cache[self._key(doc_id, round_index, batch_index)] = record
        self.written += 1
        if self.path:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return digest

    def summary(self) -> Dict[str, Any]:
        return {"trace_version": self.version, "traces_written": self.written,
                "traces_reused": self.reused,
                "traces_total": len(self._cache)}


class RawPayloadAuditor(BaseAuditor):
    """直接回放给定载荷的审计器，用于测试模式校验与非法建议拦截。"""

    source = "raw_payload"

    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload

    def audit(self, state, tier, round_index, config) -> AuditResult:
        known = {entity.entity_id: entity for entity in state.entities}
        result, errors = parse_audit_payload(
            self.payload, round_index=round_index, known_entities=known,
            source=self.source)
        if result is None:
            raise AuditError("; ".join(errors))
        result.parse_warnings.extend(errors)
        return result


class ReplayAuditor(BaseAuditor):
    """回放历史运行中审计器给出的建议（用于验证策略修复，不调用模型）。

    decisions 结构：{doc_id: {round_index: [(entity_id, action), ...]}}
    """

    version = "replay-auditor-v1"
    source = "replay_auditor"

    def __init__(self, decisions: Dict[str, Dict[int, List[Any]]]) -> None:
        self.decisions = decisions

    def audit(self, state, tier, round_index, config) -> AuditResult:
        per_round = self.decisions.get(state.doc_id, {})
        raw = per_round.get(round_index, [])
        payload = {
            "audit_id": "{}_r{}_replay".format(state.doc_id, round_index),
            "confidence": 0.0,
            "issues": [],
            "suggestions": [
                {"entity_id": entity_id, "action": action, "params": {},
                 "rationale": "replayed model decision", "confidence": 0.9}
                for entity_id, action in raw
            ],
        }
        known = {entity.entity_id: entity for entity in state.entities}
        result, errors = parse_audit_payload(
            payload, round_index=round_index, known_entities=known,
            source=self.source)
        if result is None:
            raise AuditError("回放载荷非法")
        result.parse_warnings.extend(errors)
        return result


def build_replay_decisions(records: List[Dict[str, Any]]) -> Dict[str, Dict[int, List[Any]]]:
    """从历史运行记录重建每轮"模型决策"（已应用 + 被拦截的建议）。"""
    decisions: Dict[str, Dict[int, List[Any]]] = {}
    for record in records:
        per_doc = decisions.setdefault(record["doc_id"], {})
        for round_record in record.get("rounds", []):
            round_index = round_record["round_index"]
            bucket = per_doc.setdefault(round_index, [])
            for blocked in round_record.get("blocked_actions", []):
                bucket.append((blocked["entity_id"], blocked["action"]))
        for action in record.get("action_log", []):
            bucket = per_doc.setdefault(action["round_index"], [])
            bucket.append((action["entity_id"], action["action"]))
    return decisions


def resolve_versions(auditor: Optional[BaseAuditor]) -> Dict[str, str]:
    """统一解析审计器代码版本与提示词版本，避免二者混淆。"""
    if auditor is None:
        return {"auditor_version": "none", "prompt_version": "none"}
    code_version = getattr(auditor, "version", AUDITOR_VERSION)
    prompt_version = getattr(auditor, "prompt_version", PROMPT_VERSION)
    if str(code_version).startswith("audit-prompt"):
        # 历史实现误把提示词版本写进 version；纠正并保留提示词版本
        prompt_version = code_version
        code_version = AUDITOR_VERSION
    return {"auditor_version": str(code_version),
            "prompt_version": str(prompt_version)}


def apply_versions(result, auditor: Optional[BaseAuditor]) -> None:
    versions = resolve_versions(auditor)
    result.auditor_version = versions["auditor_version"]
    result.prompt_version = versions["prompt_version"]


def build_audit_prompt(
    state: DocumentState,
    tier: Tier,
    config: Optional[PolicyConfig] = None,
    batch_entities: Optional[List[Any]] = None,
    batch_index: int = 0,
    batch_total: int = 1,
    allow_new_spans: bool = True,
    compact_retry: bool = False,
) -> List[Dict[str, str]]:
    """构造 v5 紧凑/分批审计提示词（不提供任何金标准）。

    - 每批仅列出本批实体，但保留稳定 entity_id 与批次序号；
    - 输出仅紧凑字段 + 短理由代码，禁止复述原文或长解释；
    - 文档全文仍提供（用于判断与发现漏检），但输出不返回原文；
    - 不减少任何实体：调用方按固定 batch_size 覆盖 state.entities 全部实体。
    """
    config = config or PolicyConfig()
    if batch_entities is None:
        batch_entities = list(state.entities)
    entity_lines = []
    for entity in batch_entities:
        risk = config.risk_class_of(entity.type)
        entity_lines.append("- {} | {} | {} | {}".format(
            entity.entity_id, entity.type,
            json.dumps(entity.text, ensure_ascii=False), risk))

    system = (
        "You are a clinical de-identification auditor. Return ONLY one "
        "compact JSON object; never rewrite or quote the document; no prose "
        "or long explanations. Your output length is strictly limited.\n"
        "Deterministic guardrails reject violating suggestions and keep the "
        "identifier in text:\n"
        "1. risk=direct: allowed delete,typed_mask,pseudonymize (unless rule 5).\n"
        "2. risk=direct_date: allowed generalize,pseudonymize,typed_mask,delete.\n"
        "3. risk=quasi in tier: allowed generalize,semantic_replace,"
        "pseudonymize,typed_mask,delete; keep is rejected for in-scope quasi.\n"
        "4. risk=clinical: allowed keep only; never delete/mask clinical text.\n"
        "5. False positive: if a candidate is NOT sensitive, suggest keep "
        "with r=\"fp\"; high-risk direct patterns still reject keep.\n"
        "6. Use only listed entity ids and their allowed actions; never "
        "invent ids. Assign exactly one suggestion to every listed entity "
        "that needs action; do not omit difficult entities.\n"
        "7. Missing identifiers: only when new_spans is allowed for this "
        "batch; exact contiguous substrings max 40 chars, omit offsets; "
        "y in NAME,MRN,SSN,PHONE,EMAIL,ADDRESS,HOSPITAL,ORGANIZATION,"
        "ID_NUMBER,URL,DATE,AGE,GEOGRAPHIC_LOCATION,ZIP,DEMOGRAPHIC; "
        "o is 0-based occurrence only if repeated; otherwise n=[]. Never "
        "return full sentences or document text.\n"
        "8. Output keys ONLY: doc_id, b, s, i, n. s item keys: id,a,c,r; "
        "i item keys: cat,id,sev,r; n item keys: t,y,o. r is a short code "
        "<=12 chars (dir|quasi|fp|clin|miss|other); never a sentence. "
        "Issue categories: residual_direct|quasi_risk|hard_negative|"
        "clinical_loss. Put at most one issue per entity.\n"
        "Privacy tier: {} | Batch: {}/{} | b MUST be {}.\n"
    ).format(tier.value, batch_index, batch_total, batch_index)

    schema_hint = AUDIT_SCHEMA_HINT.replace(
        '"b": 0', '"b": {}'.format(batch_index))
    user = (
        "doc_id={}\nbatch={}/{}\n\nDocument text:\n{}\n\n"
        "Assigned entities for this batch (entity_id | type | surface | risk):\n"
        "{}\n\nnew_spans allowed in this batch: {}.\n"
        "Return ONLY the compact JSON object with doc_id={} and b={}. "
        "Schema:\n{}"
    ).format(
        state.doc_id, batch_index, batch_total, state.text,
        "\n".join(entity_lines),
        "yes (exact short substrings only)" if allow_new_spans else "no (n=[])",
        state.doc_id, batch_index, schema_hint)
    if compact_retry:
        user += (
            "\nRETRY: previous output was truncated or invalid. Be ultra "
            "compact: short codes only, one suggestion per entity, no long "
            "text, include doc_id={} and b={} exactly; keep all assigned "
            "entity ids.".format(state.doc_id, batch_index))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def payload_to_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
