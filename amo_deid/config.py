"""策略配置：实体风险分级、动作合法集、隐私档位范围、序贯预算。

配置以 JSON 存储（环境未安装 PyYAML），字段缺失时回落到本文件的默认值，
非法取值直接抛错，避免"静默降级"。
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .schema import ActionType, RiskClass, Tier

# 审计器可新增的敏感片段类型白名单（不含临床类型，临床要素不得被"新增"处理）
NEW_SPAN_TYPE_WHITELIST: List[str] = [
    "NAME", "MRN", "SSN", "PHONE", "EMAIL", "ADDRESS", "HOSPITAL",
    "ORGANIZATION", "ID_NUMBER", "URL", "DATE", "AGE",
    "GEOGRAPHIC_LOCATION", "ZIP", "DEMOGRAPHIC",
]

# 实体类型 -> 风险级别（默认表，可被配置文件覆盖）
DEFAULT_ENTITY_RISK: Dict[str, str] = {
    "NAME": RiskClass.DIRECT.value,
    "MRN": RiskClass.DIRECT.value,
    "SSN": RiskClass.DIRECT.value,
    "PHONE": RiskClass.DIRECT.value,
    "EMAIL": RiskClass.DIRECT.value,
    "ADDRESS": RiskClass.DIRECT.value,
    "HOSPITAL": RiskClass.DIRECT.value,
    "ORGANIZATION": RiskClass.QUASI.value,
    "ID_NUMBER": RiskClass.DIRECT.value,
    "URL": RiskClass.DIRECT.value,
    "DATE": RiskClass.DIRECT_DATE.value,
    "AGE": RiskClass.QUASI.value,
    "GEOGRAPHIC_LOCATION": RiskClass.QUASI.value,
    "ZIP": RiskClass.QUASI.value,
    "OCCUPATION": RiskClass.QUASI.value,
    "DEMOGRAPHIC": RiskClass.QUASI.value,
    "CLINICAL": RiskClass.CLINICAL.value,
}

# 风险级别 -> 允许动作（硬护栏的第 0 层规则，LLM 不得推翻）
DEFAULT_ALLOWED_ACTIONS: Dict[str, List[str]] = {
    RiskClass.DIRECT.value: [
        ActionType.DELETE.value,
        ActionType.TYPED_MASK.value,
        ActionType.PSEUDONYMIZE.value,
    ],
    RiskClass.DIRECT_DATE.value: [
        ActionType.DELETE.value,
        ActionType.TYPED_MASK.value,
        ActionType.PSEUDONYMIZE.value,
        ActionType.GENERALIZE.value,
    ],
    RiskClass.QUASI.value: [
        ActionType.KEEP.value,
        ActionType.DELETE.value,
        ActionType.TYPED_MASK.value,
        ActionType.GENERALIZE.value,
        ActionType.PSEUDONYMIZE.value,
        ActionType.SEMANTIC_REPLACE.value,
    ],
    RiskClass.CLINICAL.value: [ActionType.KEEP.value],
    RiskClass.UNKNOWN.value: [
        ActionType.KEEP.value,
        ActionType.DELETE.value,
        ActionType.TYPED_MASK.value,
    ],
}

# 隐私档位 -> 纳入处理的风险级别（CLINICAL 始终纳入，用于保护性拦截）
DEFAULT_TIER_SCOPE: Dict[str, List[str]] = {
    Tier.L1.value: [
        RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value,
        RiskClass.CLINICAL.value],
    Tier.L2.value: [
        RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value,
        RiskClass.QUASI.value, RiskClass.CLINICAL.value],
    Tier.L3.value: [
        RiskClass.DIRECT.value, RiskClass.DIRECT_DATE.value,
        RiskClass.QUASI.value, RiskClass.CLINICAL.value],
}

# L2 只处理部分准标识符，L3 扩大范围
DEFAULT_TIER_QUASI_TYPES: Dict[str, List[str]] = {
    Tier.L1.value: [],
    Tier.L2.value: [
        "AGE", "GEOGRAPHIC_LOCATION", "ZIP", "ORGANIZATION", "DEMOGRAPHIC"],
    Tier.L3.value: [
        "AGE", "GEOGRAPHIC_LOCATION", "ZIP", "OCCUPATION",
        "ORGANIZATION", "DEMOGRAPHIC"],
}

# 每轮针对不同风险级别的默认动作（基线/无审计多算子策略使用）
DEFAULT_PREFERRED_ACTION: Dict[str, str] = {
    RiskClass.DIRECT.value: ActionType.PSEUDONYMIZE.value,
    RiskClass.DIRECT_DATE.value: ActionType.GENERALIZE.value,
    RiskClass.QUASI.value: ActionType.GENERALIZE.value,
    RiskClass.CLINICAL.value: ActionType.KEEP.value,
    RiskClass.UNKNOWN.value: ActionType.TYPED_MASK.value,
}


@dataclass
class PolicyConfig:
    max_rounds: int = 3
    max_llm_calls: int = 3
    min_exposed_improvement: int = 1
    mask_style: str = "bracket"
    protect_clinical: bool = True
    fail_closed: bool = True
    direct_safety_net: bool = True
    quasi_safety_net: bool = True
    allow_new_spans: bool = False
    allow_fp_correction: bool = False
    new_span_max_len: int = 80
    # 审计输出控制：按实体分批 + 单批输出上限 + 紧凑重试次数
    audit_batch_size: int = 40
    audit_batch_max_tokens: int = 4096
    audit_compact_retries: int = 1
    new_span_types: List[str] = field(
        default_factory=lambda: list(NEW_SPAN_TYPE_WHITELIST))
    forbid_replacement_containing_source: bool = True
    entity_risk: Dict[str, str] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_ENTITY_RISK))
    allowed_actions: Dict[str, List[str]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_ALLOWED_ACTIONS))
    tier_scope: Dict[str, List[str]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_TIER_SCOPE))
    tier_quasi_types: Dict[str, List[str]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_TIER_QUASI_TYPES))
    preferred_action: Dict[str, str] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_PREFERRED_ACTION))

    # -- 查询 ---------------------------------------------------------------
    def risk_class_of(self, entity_type: str) -> str:
        return self.entity_risk.get(entity_type, RiskClass.UNKNOWN.value)

    def is_action_allowed(self, entity_type: str, action: str) -> bool:
        risk = self.risk_class_of(entity_type)
        return action in self.allowed_actions.get(risk, [])

    def in_tier_scope(self, entity_type: str, tier: Tier) -> bool:
        risk = self.risk_class_of(entity_type)
        if risk not in self.tier_scope.get(tier.value, []):
            return False
        if risk == RiskClass.QUASI.value:
            if tier is Tier.L3:
                return True
            return entity_type in self.tier_quasi_types.get(tier.value, [])
        return True

    def preferred_for(self, entity_type: str) -> str:
        risk = self.risk_class_of(entity_type)
        preferred = self.preferred_action.get(
            risk, ActionType.TYPED_MASK.value)
        if self.is_action_allowed(entity_type, preferred):
            return preferred
        for candidate in (ActionType.TYPED_MASK.value, ActionType.DELETE.value):
            if self.is_action_allowed(entity_type, candidate):
                return candidate
        return ActionType.KEEP.value

    # -- 校验 ---------------------------------------------------------------
    def validate(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds 必须 >= 1")
        if self.max_llm_calls < 0:
            raise ValueError("max_llm_calls 必须 >= 0")
        if self.min_exposed_improvement < 0:
            raise ValueError("min_exposed_improvement 必须 >= 0")
        if self.mask_style not in ("bracket", "angle"):
            raise ValueError("mask_style 只支持 bracket / angle")
        if self.new_span_max_len < 1:
            raise ValueError("new_span_max_len 必须 >= 1")
        if self.audit_batch_size < 1:
            raise ValueError("audit_batch_size 必须 >= 1")
        if self.audit_batch_max_tokens < 1:
            raise ValueError("audit_batch_max_tokens 必须 >= 1")
        if self.audit_compact_retries < 0:
            raise ValueError("audit_compact_retries 必须 >= 0")
        for entity_type in self.new_span_types:
            if not isinstance(entity_type, str):
                raise ValueError("new_span_types 必须只包含字符串")
        for tier_key in self.tier_scope:
            Tier.parse(tier_key)
        for risk_key, actions in self.allowed_actions.items():
            if risk_key not in {item.value for item in RiskClass}:
                raise ValueError("未知风险级别 '{}'".format(risk_key))
            for action in actions:
                ActionType.parse(action)
        for entity_type, risk in self.entity_risk.items():
            if risk not in {item.value for item in RiskClass}:
                raise ValueError(
                    "实体 {} 的风险级别非法：{}".format(entity_type, risk))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_rounds": self.max_rounds,
            "max_llm_calls": self.max_llm_calls,
            "min_exposed_improvement": self.min_exposed_improvement,
            "mask_style": self.mask_style,
            "protect_clinical": self.protect_clinical,
            "fail_closed": self.fail_closed,
            "direct_safety_net": self.direct_safety_net,
            "quasi_safety_net": self.quasi_safety_net,
            "allow_new_spans": self.allow_new_spans,
            "allow_fp_correction": self.allow_fp_correction,
            "new_span_max_len": self.new_span_max_len,
            "audit_batch_size": self.audit_batch_size,
            "audit_batch_max_tokens": self.audit_batch_max_tokens,
            "audit_compact_retries": self.audit_compact_retries,
            "new_span_types": list(self.new_span_types),
            "forbid_replacement_containing_source":
                self.forbid_replacement_containing_source,
            "entity_risk": dict(self.entity_risk),
            "allowed_actions": dict(self.allowed_actions),
            "tier_scope": dict(self.tier_scope),
            "tier_quasi_types": dict(self.tier_quasi_types),
            "preferred_action": dict(self.preferred_action),
        }


def load_config(path: Optional[str] = None) -> PolicyConfig:
    """从 JSON 载入配置；None 表示使用代码内默认值。"""
    config = PolicyConfig()
    if path is None:
        config.validate()
        return config

    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("配置文件顶层必须是 JSON 对象")

    scalar_fields = (
        "max_rounds", "max_llm_calls", "min_exposed_improvement",
        "mask_style", "protect_clinical", "fail_closed",
        "direct_safety_net", "quasi_safety_net",
        "allow_new_spans", "allow_fp_correction", "new_span_max_len",
        "audit_batch_size", "audit_batch_max_tokens",
        "audit_compact_retries",
        "forbid_replacement_containing_source",
    )
    for name in scalar_fields:
        if name in raw:
            setattr(config, name, raw[name])
    if "new_span_types" in raw:
        value = raw["new_span_types"]
        if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value):
            raise ValueError("new_span_types 必须是字符串列表")
        config.new_span_types = list(value)
    dict_fields = (
        "entity_risk", "allowed_actions", "tier_scope",
        "tier_quasi_types", "preferred_action",
    )
    for name in dict_fields:
        if name in raw:
            value = raw[name]
            if not isinstance(value, dict):
                raise ValueError("配置字段 {} 必须是对象".format(name))
            setattr(config, name, value)

    config.validate()
    return config
