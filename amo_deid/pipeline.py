"""序贯处理引擎：轮次控制、预算控制、护栏执行、安全停止与结果记录。"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .auditor import Budget
from .config import PolicyConfig
from .detector import Detection, build_state
from .guardrail import Guardrail
from .policy import BasePolicy, pending_entities
from .schema import (
    ActionType,
    AppliedAction,
    DocRunResult,
    DocumentState,
    RiskClass,
    RoundRecord,
    SensitiveEntity,
    Tier,
)
from .spans import Edit, apply_edits, relocate_entities, verify_entities


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def detections_hash(detections: Sequence[Detection]) -> str:
    """冻结检测结果的指纹：用于证明各方法使用完全相同的输入。"""
    payload = "|".join(
        "{}:{}:{}".format(d.type, d.start, d.end)
        for d in sorted(detections, key=lambda x: (x.start, x.end, x.type)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def derive_date_shift(doc_id: str, seed: int) -> int:
    payload = "{}|{}".format(seed, doc_id).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return -(int(digest[:4], 16) % 150 + 30)


def unresolved_stale_entities(
    state: DocumentState, tier: Tier, config: PolicyConfig
) -> List[SensitiveEntity]:
    """未处理且仍在隐私档位范围内的 stale 实体。"""
    return [
        entity for entity in state.entities
        if entity.stale and not entity.handled
        and config.in_tier_scope(entity.type, tier)
    ]


def stale_terminal_reason(
    entities: Sequence[SensitiveEntity], config: PolicyConfig
) -> str:
    if any(config.risk_class_of(entity.type) in (
            RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value)
           for entity in entities):
        return "stale_direct_unresolved"
    return "stale_entity_unresolved"


class _OriginalSpanTracker:
    """把多轮改写中发生变化的当前文本区间映射回原始文本坐标。

    用于 TAB 官方评价：把方法实际改动的原始区间作为 masked_spans 传给
    MaskedDocument；keep/无变化替换不计入 masked_spans。
    """

    def __init__(self, text_length: int) -> None:
        if text_length <= 0:
            self.segments: List[Tuple[int, int, Optional[int], Optional[int]]] = []
        else:
            self.segments = [(0, text_length, 0, text_length)]
        self.masked_ranges: List[Tuple[int, int]] = []

    def _orig_ranges(self, start: int, end: int) -> List[Tuple[int, int]]:
        ranges: List[Tuple[int, int]] = []
        for cs, ce, os_, _ in self.segments:
            if ce <= start or cs >= end or os_ is None:
                continue
            a = max(start, cs)
            b = min(end, ce)
            if a < b:
                ranges.append((os_ + (a - cs), os_ + (b - cs)))
        ranges.sort()
        merged: List[Tuple[int, int]] = []
        for a, b in ranges:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    def update(self, old_text: str, edits: Sequence[Edit]) -> None:
        if not edits:
            return
        for edit in edits:
            if edit.replacement == old_text[edit.start:edit.end]:
                continue
            for a, b in self._orig_ranges(edit.start, edit.end):
                self.masked_ranges.append((a, b))
        ordered = sorted(edits, key=lambda e: e.start)
        old_len = len(old_text)
        new_segments: List[Tuple[int, int, Optional[int], Optional[int]]] = []

        def emit_unchanged(a: int, b: int, new_a: int) -> None:
            if a >= b:
                return
            for cs, ce, os_, oe in self.segments:
                if ce <= a or cs >= b:
                    continue
                x, y = max(a, cs), min(b, ce)
                if x >= y:
                    continue
                if os_ is None:
                    new_segments.append(
                        (new_a + (x - a), new_a + (y - a), None, None))
                else:
                    new_segments.append((
                        new_a + (x - a), new_a + (y - a),
                        os_ + (x - cs), os_ + (y - cs)))

        old_pos = 0
        new_cursor = 0
        for edit in ordered:
            emit_unchanged(old_pos, edit.start, new_cursor)
            new_cursor += edit.start - old_pos
            new_segments.append((
                new_cursor, new_cursor + len(edit.replacement), None, None))
            new_cursor += len(edit.replacement)
            old_pos = edit.end
        emit_unchanged(old_pos, old_len, new_cursor)
        self.segments = new_segments

    def merged_masked_ranges(self) -> List[List[int]]:
        ordered = sorted(self.masked_ranges)
        merged: List[List[int]] = []
        for a, b in ordered:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return merged


class DeidEngine:
    def __init__(
        self,
        config: Optional[PolicyConfig] = None,
        guardrail: Optional[Guardrail] = None,
    ) -> None:
        self.config = config or PolicyConfig()
        self.config.validate()
        self.guardrail = guardrail or Guardrail(self.config)

    # ------------------------------------------------------------------
    def run_document(
        self,
        doc_id: str,
        text: str,
        detections: Sequence[Detection],
        policy: BasePolicy,
        tier: Tier,
        policy_name: str,
        split: str = "dev",
        seed: int = 0,
        enforce_guardrail: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        config: Optional[PolicyConfig] = None,
    ) -> DocRunResult:
        started = time.time()
        config = config or self.config
        state = build_state(doc_id, text, detections, config, metadata)
        budget = Budget(max_calls=config.max_llm_calls)
        pseudonym_map: Dict[str, str] = {}
        date_shift = derive_date_shift(doc_id, seed)

        result = DocRunResult(
            doc_id=doc_id, method=policy_name, split=split, tier=tier.value,
            text_in=text, text_out=text, seed=seed)
        span_tracker = _OriginalSpanTracker(len(text))
        result.metrics["detections_hash"] = detections_hash(detections)
        result.metrics["detections_count"] = len(list(detections))
        if hasattr(policy, "reset"):
            policy.reset()

        initial_direct_ids = {
            entity.entity_id for entity in state.entities
            if config.risk_class_of(entity.type) in (
                RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value)
            and config.in_tier_scope(entity.type, tier)}
        initial_direct_surfaces = [
            entity.text for entity in state.entities
            if entity.entity_id in initial_direct_ids]

        status = "ok"
        error = ""
        stop_reason = ""
        last_blocked_signature = None

        for round_index in range(config.max_rounds):
            round_started = time.time()
            record = RoundRecord(round_index=round_index)
            before_entities = pending_entities(state, tier, config)
            record.exposed_before = len(before_entities)

            if not before_entities:
                stale_entities = unresolved_stale_entities(state, tier, config)
                if stale_entities:
                    reason = stale_terminal_reason(stale_entities, config)
                    record.stop_reason = reason
                    record.errors.extend(
                        "stale_unresolved:{}:{}".format(
                            entity.entity_id, entity.type)
                        for entity in stale_entities)
                else:
                    record.stop_reason = "all_resolved"
                record.latency_ms = (time.time() - round_started) * 1000
                result.rounds.append(record)
                stop_reason = record.stop_reason
                break

            try:
                plan = policy.plan(
                    state=state, tier=tier, round_index=round_index,
                    config=config, budget=budget,
                    pseudonym_map=pseudonym_map, date_shift_days=date_shift)
            except Exception as exc:  # 策略异常：安全停止，保留当前文本
                status = "error"
                error = "policy_error:{}:{}".format(type(exc).__name__, exc)
                record.stop_reason = "policy_error"
                record.errors.append(error)
                record.llm_calls = budget.calls
                record.latency_ms = (time.time() - round_started) * 1000
                result.rounds.append(record)
                stop_reason = "policy_error"
                break

            record.llm_calls = budget.calls
            record.audit_id = plan.audit.audit_id if plan.audit else ""
            record.audit_trace_hash = (
                plan.audit.trace_hash if plan.audit else "")
            if plan.audit is not None:
                record.audit_suggestions = [
                    s.to_dict() for s in plan.audit.suggestions]
                record.audit_issues = [
                    i.to_dict() for i in plan.audit.issues]
                record.audit_batch_count = plan.audit.batch_count
                record.audit_retry_count = plan.audit.retry_count
                record.audit_truncated_responses = (
                    plan.audit.truncated_responses)
                record.audit_merge_conflicts = len(
                    plan.audit.merge_conflicts)
            record.planned_actions = len(plan.requests)
            record.errors.extend(plan.errors)
            record.new_span_log = list(plan.new_span_log)

            if plan.stop_reason == "audit_failed":
                status = "error"
                error = error or "audit_failed:{}".format(
                    "; ".join(plan.errors[:2]))

            if plan.stop_reason:
                record.stop_reason = plan.stop_reason
                record.latency_ms = (time.time() - round_started) * 1000
                result.rounds.append(record)
                stop_reason = plan.stop_reason
                break

            if enforce_guardrail:
                # 使用本次文档实际生效的配置，避免方法级开关（如误报纠正）
                # 只传到策略却传不到护栏
                guardrail = (self.guardrail if config is self.config
                             else Guardrail(config))
                approved, blocked = guardrail.screen(
                    state, plan.requests, tier)
            else:
                approved, blocked = list(plan.requests), []
            record.blocked_actions = blocked
            if hasattr(policy, "record_blocked"):
                policy.record_blocked(blocked)

            # 同一组动作被同一组规则反复拦截时停止，避免继续消耗调用预算
            if blocked:
                signature = tuple(sorted(
                    (decision.entity_id, decision.action, decision.rule_id)
                    for decision in blocked))
                if signature == last_blocked_signature:
                    record.stop_reason = "guardrail_stalled"
                    record.latency_ms = (time.time() - round_started) * 1000
                    result.rounds.append(record)
                    stop_reason = "guardrail_stalled"
                    break
                last_blocked_signature = signature

            if not approved:
                at_last_round = round_index >= config.max_rounds - 1
                if at_last_round or not hasattr(policy, "record_blocked"):
                    record.stop_reason = "no_approved_actions"
                    record.latency_ms = (time.time() - round_started) * 1000
                    result.rounds.append(record)
                    stop_reason = "no_approved_actions"
                    break
                # 建议全部被拦截：留给策略下一轮改用合法动作后重试
                record.stop_reason = "all_blocked_retry"
                record.latency_ms = (time.time() - round_started) * 1000
                result.rounds.append(record)
                last_blocked_signature = None
                state.round_index = round_index + 1
                continue

            edits: List[Edit] = []
            action_records: List[Tuple[SensitiveEntity, AppliedAction]] = []
            for request in approved:
                entity = state.entity_by_id(request.entity_id)
                if entity is None:
                    continue
                edits.append(Edit(
                    start=entity.start, end=entity.end,
                    replacement=request.replacement,
                    entity_id=entity.entity_id))
                action_records.append((entity, AppliedAction(
                    action=request.action,
                    entity_id=entity.entity_id,
                    entity_type=entity.type,
                    original_text=entity.text,
                    replacement=request.replacement,
                    round_index=round_index,
                    reason=request.reason)))

            report = apply_edits(state.text, edits)
            if report.errors:
                status = "error"
                error = "apply_edits:{}".format("; ".join(report.errors))
                record.stop_reason = "apply_failed"
                record.errors.extend(report.errors)
                record.latency_ms = (time.time() - round_started) * 1000
                result.rounds.append(record)
                stop_reason = "apply_failed"
                break

            old_text = state.text
            span_tracker.update(old_text, edits)
            state.text = report.text
            state.entities, warnings = relocate_entities(
                old_text, state.text, state.entities, edits)
            record.errors.extend(warnings)

            integrity = verify_entities(state.text, state.entities)
            if integrity:
                record.errors.extend(integrity)
                status = "error" if status == "ok" else status
                error = error or "span_integrity:{}".format(
                    "; ".join(integrity[:3]))

            for entity, action in action_records:
                entity.handled = True
                entity.history.append({
                    "round": round_index,
                    "action": action.action,
                    "replacement": action.replacement,
                })
                state.action_log.append(action)
                result.action_log.append(action)

            record.applied_actions = len(action_records)
            record.exposed_after = len(pending_entities(state, tier, config))
            state.round_index = round_index + 1
            record.latency_ms = (time.time() - round_started) * 1000

            improvement = record.exposed_before - record.exposed_after
            stale_entities = unresolved_stale_entities(state, tier, config)
            if record.exposed_after == 0 and not stale_entities:
                record.stop_reason = "all_resolved"
            elif stale_entities and record.exposed_after == 0:
                record.stop_reason = stale_terminal_reason(
                    stale_entities, config)
                record.errors.extend(
                    "stale_unresolved:{}:{}".format(
                        entity.entity_id, entity.type)
                    for entity in stale_entities)
            elif improvement < config.min_exposed_improvement:
                record.stop_reason = "no_improvement"
            elif round_index + 1 >= config.max_rounds:
                record.stop_reason = "max_rounds_reached"
            elif budget.remaining <= 0 and getattr(policy, "uses_audit", False):
                record.stop_reason = "budget_exhausted"

            result.rounds.append(record)
            if record.stop_reason:
                stop_reason = record.stop_reason
                break

        unresolved_stale = unresolved_stale_entities(state, tier, config)
        stale_reason = (
            stale_terminal_reason(unresolved_stale, config)
            if unresolved_stale else "")
        prior_stop_reason = (
            result.rounds[-1].stop_reason if result.rounds else stop_reason)
        if unresolved_stale:
            if not result.rounds:
                result.rounds.append(RoundRecord(round_index=0))
            last = result.rounds[-1]
            last.stop_reason = stale_reason
            existing_errors = set(last.errors)
            for entity in unresolved_stale:
                message = "stale_unresolved:{}:{}".format(
                    entity.entity_id, entity.type)
                if message not in existing_errors:
                    last.errors.append(message)
                    existing_errors.add(message)
            stop_reason = stale_reason
            status = "controlled_failure"
            error = error or stale_reason
            if prior_stop_reason and prior_stop_reason != stale_reason:
                result.metrics["prior_stop_reason"] = prior_stop_reason

        result.text_out = state.text
        result.llm_calls = budget.calls
        result.latency_ms = (time.time() - started) * 1000
        result.status = status
        result.error = error
        if result.rounds and not result.rounds[-1].stop_reason:
            result.rounds[-1].stop_reason = stop_reason or "max_rounds_reached"
        result.metrics["stop_reason"] = (
            result.rounds[-1].stop_reason if result.rounds else "no_rounds")
        result.metrics["quarantine"] = bool(unresolved_stale)
        result.metrics["quarantine_reason"] = stale_reason
        result.metrics["stale_unresolved_n"] = len(unresolved_stale)
        result.metrics["stale_unresolved_direct_n"] = sum(
            1 for entity in unresolved_stale
            if config.risk_class_of(entity.type) in (
                RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value))
        result.metrics["pending_after"] = len(
            pending_entities(state, tier, config))
        result.metrics["guardrail_blocked"] = sum(
            len(r.blocked_actions) for r in result.rounds)

        # 策略内安全指标：检测到的直接标识符中，最终仍以原文暴露的数量
        # 注意：被替换的实体已从 state.entities 中移除，故以下两处口径：
        #   分母 = 文档初始检测到的范围内直接标识符数
        #   分子 = 结束时仍以原文出现在文本中的直接标识符数
        still_exposed = {
            entity.entity_id for entity in state.exposed_entities()
            if config.risk_class_of(entity.type) in (
                RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value)}
        result.metrics["detected_direct_n"] = len(initial_direct_ids)
        result.metrics["unsafe_detected_direct"] = len(
            initial_direct_ids & still_exposed)
        # 出现级残留：同一标识符的其他提及未被检出时，表面形式仍留在文本中
        final_lower = state.text.lower()
        result.metrics["unsafe_detected_surfaces"] = len([
            surface for surface in initial_direct_surfaces
            if surface and surface.lower() in final_lower])

        # 机制能力计数：审计器能否提出新 span、能否纠正误报
        result.metrics["unknown_entity_suggestions"] = sum(
            1 for r in result.rounds for e in r.errors
            if "不在当前文档实体表" in e)
        result.metrics["blocked_keep_direct"] = sum(
            1 for r in result.rounds for d in r.blocked_actions
            if _field(d, "action") == ActionType.KEEP.value
            and _field(d, "rule_id") == "G2_action_not_allowed")
        result.metrics["quasi_keep_rejected"] = sum(
            1 for a in result.action_log
            if "in_scope_quasi_keep_rejected" in a.reason)
        # 新增片段候选的接受/拒绝统计（按拒绝原因分开记录）
        span_log = [entry for r in result.rounds for entry in r.new_span_log]
        result.metrics["new_span_proposed"] = len(span_log)
        result.metrics["new_span_accepted"] = sum(
            1 for entry in span_log if entry.get("status") == "accepted")
        for status in ("invalid_span", "overlap_rejected",
                       "duplicate_rejected", "out_of_scope"):
            result.metrics["new_span_" + status] = sum(
                1 for entry in span_log if entry.get("status") == status)
        # 误报纠正与高危锁定
        result.metrics["fp_corrections"] = sum(
            1 for a in result.action_log
            if "fp_correction_keep" in a.reason)
        result.metrics["high_risk_locked_keep"] = sum(
            1 for r in result.rounds for d in r.blocked_actions
            if _field(d, "rule_id") == "G2_high_risk_locked") + sum(
            1 for a in result.action_log
            if "high_risk_keep_rejected" in a.reason)
        result.metrics["not_released"] = sum(
            1 for r in result.rounds for e in r.errors
            if e.startswith("not_released:"))
        result.metrics["audit_trace_hashes"] = [
            r.audit_trace_hash for r in result.rounds if r.audit_trace_hash]
        result.metrics["audit_batch_count"] = sum(
            r.audit_batch_count for r in result.rounds)
        result.metrics["audit_retry_count"] = sum(
            r.audit_retry_count for r in result.rounds)
        result.metrics["audit_truncated_responses"] = sum(
            r.audit_truncated_responses for r in result.rounds)
        result.metrics["audit_merge_conflicts"] = sum(
            r.audit_merge_conflicts for r in result.rounds)
        result.metrics["masked_original_spans"] = (
            span_tracker.merged_masked_ranges())
        result.metrics["masked_original_span_count"] = len(
            result.metrics["masked_original_spans"])
        return result
