"""评价指标：隐私残余风险、过度脱敏与下游任务效用。

所有指标只读取**金标准**（仅用于评价），不参与任何策略决策。
下游医学信息抽取使用词典代理抽取器，后续可替换为真实模型，指标定义保持不变。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .lexicon import clinical_terms_in_text

DIRECT_GOLD_TYPES = {
    "NAME", "MRN", "SSN", "PHONE", "EMAIL", "ADDRESS", "HOSPITAL",
    "ID_NUMBER", "URL", "DATE",
}
QUASI_GOLD_TYPES = {"AGE", "GEOGRAPHIC_LOCATION", "ZIP", "OCCUPATION"}
MIN_SURFACE_LENGTH = 3


def _present(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    return needle.lower() in haystack.lower()


def _usable(surface: str) -> bool:
    return len(surface.strip()) >= MIN_SURFACE_LENGTH


def _term_set(terms: Iterable[Dict[str, Any]]) -> Set[str]:
    return {str(term["term"]).lower() for term in terms if term.get("term")}


def precision_recall_f1(predicted: Set[str], gold: Set[str]) -> Dict[str, float]:
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def extract_ie_terms(text: str) -> Set[str]:
    return {term.lower() for term, _, _, _ in clinical_terms_in_text(text)}


def evaluate_document(
    text_in: str,
    text_out: str,
    gold: Dict[str, Any],
    detected_spans: Optional[Sequence[Tuple[int, int]]] = None,
    injected_fp_surfaces: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    phi = gold.get("phi", []) or []
    direct = [item for item in phi if item.get("type") in DIRECT_GOLD_TYPES]
    quasi = [item for item in phi if item.get("type") in QUASI_GOLD_TYPES]

    direct_usable = [item for item in direct if _usable(item["text"])]
    direct_leaked = [item for item in direct_usable
                     if _present(text_out, item["text"])]
    quasi_usable = [item for item in quasi if _usable(item["text"])]
    quasi_leaked = [item for item in quasi_usable
                    if _present(text_out, item["text"])]

    # 条件指标：只在"已被检测到"的直接标识符上统计，隔离检测漏检的影响
    detected_direct_n = 0
    detected_direct_leaked = 0
    if detected_spans is not None:
        spans = list(detected_spans)
        for item in direct_usable:
            if not any(item["start"] < end and item["end"] > start
                       for start, end in spans):
                continue
            detected_direct_n += 1
            if _present(text_out, item["text"]):
                detected_direct_leaked += 1

    hard_negatives = [item for item in gold.get("hard_negatives", []) or []
                      if _usable(item["text"])]
    hard_negative_altered = [item for item in hard_negatives
                             if not _present(text_out, item["text"])]

    clinical = gold.get("clinical_terms", []) or []
    clinical_gold = _term_set(clinical)
    clinical_retained = [term for term in clinical
                         if _present(text_out, str(term["term"]))]
    clinical_rate = (
        len(clinical_retained) / len(clinical) if clinical else 1.0)

    ie_out = extract_ie_terms(text_out)
    ie_in = extract_ie_terms(text_in)
    ie_scores = precision_recall_f1(ie_out, clinical_gold)
    ie_scores_in = precision_recall_f1(ie_in, clinical_gold)

    # 注入误检片段（非 PHI）被改率：衡量过度脱敏，而不是把非 PHI 标成金标准
    injected = [s for s in (injected_fp_surfaces or []) if _usable(s)]
    injected_altered = [s for s in injected if not _present(text_out, s)]

    return {
        "doc_hard_leak": 1.0 if direct_leaked else 0.0,
        "direct_residual_rate":
            len(direct_leaked) / len(direct_usable) if direct_usable else 0.0,
        "detected_direct_leak_rate": (
            detected_direct_leaked / detected_direct_n
            if detected_direct_n else 0.0),
        "quasi_residual_rate":
            len(quasi_leaked) / len(quasi_usable) if quasi_usable else 0.0,
        "hard_negative_alteration_rate":
            len(hard_negative_altered) / len(hard_negatives)
            if hard_negatives else 0.0,
        "clinical_term_recall": clinical_rate,
        "injected_fp_alteration_rate": (
            len(injected_altered) / len(injected) if injected else 0.0),
        "n_injected_fp": float(len(injected)),
        "n_injected_fp_altered": float(len(injected_altered)),
        "ie_precision": ie_scores["precision"],
        "ie_recall": ie_scores["recall"],
        "ie_f1": ie_scores["f1"],
        "ie_f1_original": ie_scores_in["f1"],
        "length_ratio": len(text_out) / len(text_in) if text_in else 1.0,
        "n_direct_gold": float(len(direct_usable)),
        "n_detected_direct": float(detected_direct_n),
        "n_quasi_gold": float(len(quasi_usable)),
        "n_clinical_gold": float(len(clinical)),
    }


METRIC_KEYS = [
    "doc_hard_leak",
    "direct_residual_rate",
    "detected_direct_leak_rate",
    "quasi_residual_rate",
    "hard_negative_alteration_rate",
    "clinical_term_recall",
    "injected_fp_alteration_rate",
    "ie_precision",
    "ie_recall",
    "ie_f1",
    "ie_f1_original",
    "length_ratio",
]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sample_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def wilson_interval(successes: float, total: int,
                    z: float = 1.96) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def aggregate(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """按方法聚合文档级指标。records 需含 method 与 metrics。"""
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_method.setdefault(record["method"], []).append(record)

    summary: Dict[str, Any] = {}
    for method, items in sorted(by_method.items()):
        metrics = [item["metrics"] for item in items]
        entry: Dict[str, Any] = {"n_docs": len(items)}
        for key in METRIC_KEYS:
            values = [float(m.get(key, 0.0)) for m in metrics]
            entry[key + "_mean"] = _mean(values)
            entry[key + "_std"] = _sample_std(values)
        leaks = sum(float(m.get("doc_hard_leak", 0.0)) for m in metrics)
        low, high = wilson_interval(leaks, len(items))
        entry["doc_hard_leak_rate"] = leaks / len(items) if items else 0.0
        entry["doc_hard_leak_ci_low"] = low
        entry["doc_hard_leak_ci_high"] = high
        entry["llm_calls_mean"] = _mean(
            [float(item.get("llm_calls", 0)) for item in items])
        entry["latency_ms_mean"] = _mean(
            [float(item.get("latency_ms", 0.0)) for item in items])
        entry["error_rate"] = _mean(
            [1.0 if item.get("status") != "ok" else 0.0 for item in items])
        entry["blocked_actions_total"] = int(sum(
            int(item.get("metrics", {}).get("guardrail_blocked", 0))
            for item in items))
        entry["unsafe_detected_direct_total"] = int(sum(
            int(item.get("metrics", {}).get("unsafe_detected_direct", 0))
            for item in items))
        entry["detected_direct_total"] = int(sum(
            int(item.get("metrics", {}).get("detected_direct_n", 0))
            for item in items))
        entry["unsafe_surface_total"] = int(sum(
            int(item.get("metrics", {}).get("unsafe_detected_surfaces", 0))
            for item in items))
        entry["injected_fp_total"] = int(sum(
            int(item.get("metrics", {}).get("n_injected_fp", 0))
            for item in items))
        entry["injected_fp_altered_total"] = int(sum(
            int(item.get("metrics", {}).get("n_injected_fp_altered", 0))
            for item in items))
        for key in ("unknown_entity_suggestions", "blocked_keep_direct",
                    "quasi_keep_rejected", "new_span_proposed",
                    "new_span_accepted", "new_span_invalid_span",
                    "new_span_overlap_rejected",
                    "new_span_duplicate_rejected", "new_span_out_of_scope",
                    "fp_corrections", "high_risk_locked_keep",
                    "not_released"):
            entry[key + "_total"] = int(sum(
                int(item.get("metrics", {}).get(key, 0)) for item in items))
        summary[method] = entry
    return summary


def compare_methods(
    summary: Dict[str, Any], baseline: str, target: str
) -> Dict[str, Any]:
    """给出目标方法与基线的差值（点估计）与方向说明，不含显著性推断。"""
    if baseline not in summary or target not in summary:
        return {}
    base = summary[baseline]
    targ = summary[target]
    keys = (
        "doc_hard_leak_rate", "direct_residual_rate_mean",
        "quasi_residual_rate_mean", "ie_f1_mean",
        "clinical_term_recall_mean", "hard_negative_alteration_rate_mean",
        "llm_calls_mean",
    )
    diffs = {}
    for key in keys:
        base_value = float(base.get(key, 0.0))
        targ_value = float(targ.get(key, 0.0))
        diffs[key] = {
            "baseline": base_value,
            "target": targ_value,
            "delta": targ_value - base_value,
        }
    return diffs
