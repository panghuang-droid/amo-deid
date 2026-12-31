"""算子决策策略：基线方法与审计引导的序贯策略。

所有策略共享同一份冻结检测输出，只比较"检测之后"的算子决策，
因此满足受控策略轨道的公平性要求。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .auditor import AuditError, BaseAuditor, Budget, BudgetExceeded
from .config import PolicyConfig
from .guardrail import (
    ActionRequest, build_request, high_risk_rule_of, validate_new_spans)
from .schema import (
    ActionType,
    AuditResult,
    DocumentState,
    RiskClass,
    SensitiveEntity,
    Tier,
)


@dataclass
class PolicyPlan:
    requests: List[ActionRequest] = field(default_factory=list)
    audit: Optional[AuditResult] = None
    llm_calls: int = 0
    stop_reason: str = ""
    errors: List[str] = field(default_factory=list)
    # 审计器提出的新增片段（已通过确定性校验并加入状态）
    new_entities: List[SensitiveEntity] = field(default_factory=list)
    new_span_log: List[Dict[str, Any]] = field(default_factory=list)


def pending_entities(
    state: DocumentState, tier: Tier, config: PolicyConfig
) -> List[SensitiveEntity]:
    """尚未决策、仍在范围内可见的实体（策略内部进度信号，不使用金标准）。"""
    return [
        entity for entity in state.exposed_entities()
        if config.in_tier_scope(entity.type, tier)
    ]


class BasePolicy:
    name = "base"
    uses_audit = False
    max_effective_rounds = 1

    def reset(self) -> None:
        """每篇文档开始前重置内部状态。"""

    def record_blocked(self, decisions) -> None:
        """接收上一轮被硬护栏拒绝的动作，供下一轮改用合法动作。"""

    def plan(
        self,
        state: DocumentState,
        tier: Tier,
        round_index: int,
        config: PolicyConfig,
        budget: Budget,
        pseudonym_map: Dict[str, str],
        date_shift_days: int = 0,
    ) -> PolicyPlan:
        raise NotImplementedError

    # -- 公共辅助 -----------------------------------------------------------
    def _request_for(
        self,
        state: DocumentState,
        entity: SensitiveEntity,
        action: str,
        config: PolicyConfig,
        pseudonym_map: Dict[str, str],
        date_shift_days: int,
        reason: str,
    ) -> ActionRequest:
        return build_request(
            doc_state=state, entity=entity, action=action,
            params={}, config=config, pseudonym_map=pseudonym_map,
            date_shift_days=date_shift_days, reason=reason,
            source=self.name)


class FixedTypedMaskPolicy(BasePolicy):
    name = "fixed_typed_mask"

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        if round_index > 0:
            return PolicyPlan(stop_reason="single_pass_done")
        requests = [
            self._request_for(state, entity, ActionType.TYPED_MASK.value,
                              config, pseudonym_map, date_shift_days,
                              "固定掩码基线")
            for entity in pending_entities(state, tier, config)
        ]
        return PolicyPlan(requests=requests)


class DeletePolicy(BasePolicy):
    name = "fixed_delete"

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        if round_index > 0:
            return PolicyPlan(stop_reason="single_pass_done")
        requests = [
            self._request_for(state, entity, ActionType.DELETE.value,
                              config, pseudonym_map, date_shift_days,
                              "删除基线")
            for entity in pending_entities(state, tier, config)
        ]
        return PolicyPlan(requests=requests)


class BestSingleOpPolicy(BasePolicy):
    """固定使用某一个算子的最佳单算子基线。"""

    def __init__(self, action: str) -> None:
        self.action = action
        self.name = "single_op_{}".format(action)

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        if round_index > 0:
            return PolicyPlan(stop_reason="single_pass_done")
        requests = [
            self._request_for(state, entity, self.action, config,
                              pseudonym_map, date_shift_days,
                              "单算子基线:{}".format(self.action))
            for entity in pending_entities(state, tier, config)
        ]
        return PolicyPlan(requests=requests)


class MultiOpNoAuditPolicy(BasePolicy):
    """无审计的单次多算子策略：按实体风险级别一次性选择默认动作。"""

    name = "multi_op_no_audit"

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        if round_index > 0:
            return PolicyPlan(stop_reason="single_pass_done")
        requests = []
        for entity in pending_entities(state, tier, config):
            action = config.preferred_for(entity.type)
            requests.append(self._request_for(
                state, entity, action, config, pseudonym_map,
                date_shift_days, "无审计多算子"))
        return PolicyPlan(requests=requests)


class AmoDeidPolicy(BasePolicy):
    """审计引导的多算子序贯策略（AMO-DeID）。

    关键闭环：若审计建议被硬护栏拒绝，下一轮对该实体改用**该风险级别下
    优先级最高的合法安全动作**；若审计未给出任何可用建议，或已到最后一轮，
    对仍暴露的直接标识符启用"安全网"（按允许动作集兜底），确保不会因为
    模型建议不合法而让标识符以原文形式留在文本里。
    """

    name = "amo_deid"
    uses_audit = True
    # 直接标识符 keep 锁：关闭护栏的消融会同时关闭它，用于检验护栏必要性
    direct_keep_locked = True

    FALLBACK_ORDER = {
        RiskClass.DIRECT.value: [ActionType.PSEUDONYMIZE.value,
                                 ActionType.TYPED_MASK.value,
                                 ActionType.DELETE.value],
        RiskClass.DIRECT_DATE.value: [ActionType.GENERALIZE.value,
                                      ActionType.PSEUDONYMIZE.value,
                                      ActionType.TYPED_MASK.value,
                                      ActionType.DELETE.value],
        RiskClass.QUASI.value: [ActionType.GENERALIZE.value,
                                ActionType.SEMANTIC_REPLACE.value,
                                ActionType.TYPED_MASK.value,
                                ActionType.DELETE.value],
        RiskClass.CLINICAL.value: [ActionType.KEEP.value],
        RiskClass.UNKNOWN.value: [ActionType.TYPED_MASK.value,
                                  ActionType.DELETE.value],
    }

    def __init__(self, auditor: BaseAuditor) -> None:
        self.auditor = auditor
        self.name = "amo_deid" if auditor.source == "rule_auditor" else (
            "amo_deid:{}".format(auditor.source))
        self._blocked: Dict[str, set] = {}

    def reset(self) -> None:
        self._blocked = {}

    def record_blocked(self, decisions) -> None:
        for decision in decisions:
            self._blocked.setdefault(decision.entity_id, set()).add(
                decision.action)

    def _fallback_action(self, entity: SensitiveEntity,
                         config: PolicyConfig) -> str:
        blocked = self._blocked.get(entity.entity_id, set())
        risk = config.risk_class_of(entity.type)
        for action in self.FALLBACK_ORDER.get(risk, []):
            if action in blocked:
                continue
            if not config.is_action_allowed(entity.type, action):
                continue
            return action
        return ""

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        remaining = pending_entities(state, tier, config)
        if not remaining:
            return PolicyPlan(stop_reason="no_pending_entities")

        try:
            budget.consume(1)
        except BudgetExceeded as exc:
            return PolicyPlan(stop_reason="budget_exhausted",
                              errors=[str(exc)])

        try:
            audit = self.auditor.audit(state, tier, round_index, config)
        except BudgetExceeded as exc:
            return PolicyPlan(stop_reason="budget_exhausted", llm_calls=1,
                              errors=[str(exc)])
        except AuditError as exc:
            return PolicyPlan(stop_reason="audit_failed", llm_calls=1,
                              errors=[str(exc)])
        except Exception as exc:  # 审计器任何异常都不得中断安全状态
            return PolicyPlan(stop_reason="audit_failed", llm_calls=1,
                              errors=["{}: {}".format(type(exc).__name__, exc)])

        requests: List[ActionRequest] = []
        errors: List[str] = list(audit.parse_warnings)
        covered: set = set()

        # 审计增强：新增片段候选必须经确定性校验后才进入实体集合
        new_entities: List[SensitiveEntity] = []
        new_span_log: List[Dict[str, Any]] = []
        if config.allow_new_spans and audit.new_spans:
            new_entities, new_span_log = validate_new_spans(
                state, audit.new_spans, tier, config)
            for entity in new_entities:
                covered.add(entity.entity_id)
                action = self._fallback_action(entity, config)
                if not action:
                    errors.append(
                        "新增片段 {} 无可用合法动作".format(entity.entity_id))
                    continue
                requests.append(build_request(
                    doc_state=state, entity=entity, action=action, params={},
                    config=config, pseudonym_map=pseudonym_map,
                    date_shift_days=date_shift_days,
                    reason="auditor_new_span:{}".format(action),
                    source="auditor_new_span"))

        for suggestion in audit.suggestions:
            entity = state.entity_by_id(suggestion.entity_id)
            if entity is None or entity.stale:
                errors.append(
                    "建议对应实体不可用：{}".format(suggestion.entity_id))
                continue
            if not config.in_tier_scope(entity.type, tier):
                errors.append(
                    "建议超出隐私档位范围：{}".format(suggestion.entity_id))
                continue
            if suggestion.action in self._blocked.get(entity.entity_id, set()):
                # 该动作已被护栏拒绝过，本轮直接走合法回退，避免重复无效建议
                action = self._fallback_action(entity, config)
                if not action:
                    errors.append(
                        "实体 {} 无可用合法回退动作".format(entity.entity_id))
                    continue
                requests.append(build_request(
                    doc_state=state, entity=entity, action=action, params={},
                    config=config, pseudonym_map=pseudonym_map,
                    date_shift_days=date_shift_days,
                    reason="guardrail_fallback:被拒绝动作={}".format(
                        suggestion.action),
                    source=entity.entity_id))
                covered.add(entity.entity_id)
                continue

            # 高风险内容规则优先于审计建议：keep 一律改走合法回退
            if (suggestion.action == ActionType.KEEP.value
                    and high_risk_rule_of(entity)):
                action = self._fallback_action(entity, config)
                if not action:
                    errors.append("not_released:{}:{}".format(
                        entity.entity_id, entity.type))
                    covered.add(entity.entity_id)
                    continue
                requests.append(build_request(
                    doc_state=state, entity=entity, action=action, params={},
                    config=config, pseudonym_map=pseudonym_map,
                    date_shift_days=date_shift_days,
                    reason="policy:high_risk_keep_rejected:{}".format(
                        high_risk_rule_of(entity)),
                    source=entity.entity_id))
                covered.add(entity.entity_id)
                continue

            # 直接标识符的 keep 在主方法中一律不可用（误报纠正仅限探索性消融）
            if (suggestion.action == ActionType.KEEP.value
                    and self.direct_keep_locked
                    and config.risk_class_of(entity.type) in (
                        RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value)
                    and not config.is_action_allowed(
                        entity.type, ActionType.KEEP.value)
                    and not config.allow_fp_correction):
                action = self._fallback_action(entity, config)
                if not action:
                    errors.append("not_released:{}:{}".format(
                        entity.entity_id, entity.type))
                    covered.add(entity.entity_id)
                    continue
                requests.append(build_request(
                    doc_state=state, entity=entity, action=action, params={},
                    config=config, pseudonym_map=pseudonym_map,
                    date_shift_days=date_shift_days,
                    reason="policy:direct_keep_rejected",
                    source=entity.entity_id))
                covered.add(entity.entity_id)
                continue

            # 档位语义：范围内准标识符必须被处理，keep 与隐私档位冲突
            if (suggestion.action == ActionType.KEEP.value
                    and config.risk_class_of(entity.type)
                    == RiskClass.QUASI.value):
                action = self._fallback_action(entity, config)
                if action:
                    requests.append(build_request(
                        doc_state=state, entity=entity, action=action,
                        params={}, config=config,
                        pseudonym_map=pseudonym_map,
                        date_shift_days=date_shift_days,
                        reason="policy:in_scope_quasi_keep_rejected",
                        source=entity.entity_id))
                    covered.add(entity.entity_id)
                    continue

            risk = config.risk_class_of(entity.type)
            is_fp_correction = (
                suggestion.action == ActionType.KEEP.value
                and risk in (RiskClass.DIRECT.value,
                             RiskClass.DIRECT_DATE.value))
            requests.append(build_request(
                doc_state=state, entity=entity, action=suggestion.action,
                params=suggestion.params, config=config,
                pseudonym_map=pseudonym_map,
                date_shift_days=date_shift_days,
                reason="{}:{}:{}".format(
                    "policy:fp_correction_keep"
                    if is_fp_correction else "audit",
                    suggestion.action, suggestion.rationale[:80]),
                source=entity.entity_id))
            covered.add(entity.entity_id)

        # 安全网：最后一轮或审计无可用建议时，仍未处理的范围内实体必须兜底
        last_round = round_index >= config.max_rounds - 1
        if last_round or not requests:
            for entity in remaining:
                if entity.entity_id in covered:
                    continue
                risk = config.risk_class_of(entity.type)
                is_direct = risk in (RiskClass.DIRECT.value,
                                     RiskClass.DIRECT_DATE.value)
                is_quasi = risk == RiskClass.QUASI.value
                if is_direct and not config.direct_safety_net:
                    continue
                if is_quasi and not config.quasi_safety_net:
                    continue
                if not (is_direct or is_quasi):
                    continue
                action = self._fallback_action(entity, config)
                if not action:
                    continue
                requests.append(build_request(
                    doc_state=state, entity=entity, action=action, params={},
                    config=config, pseudonym_map=pseudonym_map,
                    date_shift_days=date_shift_days,
                    reason="safety_net:范围内实体不得以原文残留",
                    source=entity.entity_id))
                covered.add(entity.entity_id)

        if last_round:
            # 无合法动作时不得静默保留原文：逐实体登记 not_released
            for entity in remaining:
                if entity.entity_id in covered:
                    continue
                risk = config.risk_class_of(entity.type)
                if (risk in (RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value)
                        and config.in_tier_scope(entity.type, tier)):
                    errors.append("not_released:{}:{}".format(
                        entity.entity_id, entity.type))

        if not requests:
            return PolicyPlan(
                audit=audit, llm_calls=1,
                stop_reason="no_valid_actions", errors=errors,
                new_entities=new_entities, new_span_log=new_span_log)

        return PolicyPlan(requests=requests, audit=audit, llm_calls=1,
                          errors=errors, new_entities=new_entities,
                          new_span_log=new_span_log)


class AmoDeidNoGuardrailPolicy(AmoDeidPolicy):
    """消融：跳过护栏（仅用于受控研究评价，输出不得视为可部署结果）。"""

    direct_keep_locked = False

    def __init__(self, auditor: BaseAuditor) -> None:
        super().__init__(auditor)
        self.name = "amo_deid_no_guardrail"


def build_policy(name: str, auditor: Optional[BaseAuditor] = None) -> BasePolicy:
    if name == "fixed_typed_mask":
        return FixedTypedMaskPolicy()
    if name == "fixed_delete":
        return DeletePolicy()
    if name.startswith("single_op_"):
        action = name[len("single_op_"):]
        ActionType.parse(action)
        return BestSingleOpPolicy(action)
    if name == "multi_op_no_audit":
        return MultiOpNoAuditPolicy()
    if name in ("amo_deid", "amo_deid_no_guardrail",
                "amo_deid_no_safety_net"):
        if auditor is None:
            raise ValueError("{} 需要审计器".format(name))
        if name == "amo_deid_no_guardrail":
            return AmoDeidNoGuardrailPolicy(auditor)
        policy = AmoDeidPolicy(auditor)
        if name == "amo_deid_no_safety_net":
            policy.name = "amo_deid_no_safety_net"
        return policy
    raise ValueError("未知策略 '{}'".format(name))


ALL_METHOD_NAMES: List[str] = [
    "fixed_typed_mask",
    "fixed_delete",
    "single_op_typed_mask",
    "single_op_pseudonymize",
    "single_op_generalize",
    "single_op_semantic_replace",
    "multi_op_no_audit",
    "amo_deid",
    "amo_deid_no_safety_net",
    "amo_deid_no_guardrail",
]
