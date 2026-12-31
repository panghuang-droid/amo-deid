"""AMO-DeID：审计引导的多算子序贯隐私—效用优化原型。"""

from .schema import (  # noqa: F401
    ActionType,
    AuditResult,
    AuditSuggestion,
    CONFIG_VERSION,
    DocRunResult,
    DocumentState,
    RiskClass,
    SensitiveEntity,
    Tier,
)
from .config import PolicyConfig, load_config  # noqa: F401
from .detector import Detection, RuleDetector, build_state, freeze_detections  # noqa: F401
from .guardrail import ActionRequest, Guardrail, build_request  # noqa: F401
from .auditor import (  # noqa: F401
    AuditError,
    BaseAuditor,
    Budget,
    BudgetExceeded,
    RuleAuditor,
    build_audit_prompt,
)
from .policy import BasePolicy, build_policy, pending_entities  # noqa: F401
from .pipeline import DeidEngine, derive_date_shift  # noqa: F401
from .metrics import aggregate, compare_methods, evaluate_document  # noqa: F401

__all__ = [
    "ActionType", "AuditResult", "AuditSuggestion", "CONFIG_VERSION",
    "DocRunResult", "DocumentState", "RiskClass", "SensitiveEntity", "Tier",
    "PolicyConfig", "load_config",
    "Detection", "RuleDetector", "build_state", "freeze_detections",
    "ActionRequest", "Guardrail", "build_request",
    "AuditError", "BaseAuditor", "Budget", "BudgetExceeded", "RuleAuditor",
    "build_audit_prompt",
    "BasePolicy", "build_policy", "pending_entities",
    "DeidEngine", "derive_date_shift",
    "aggregate", "compare_methods", "evaluate_document",
]

__version__ = "0.1.0"
