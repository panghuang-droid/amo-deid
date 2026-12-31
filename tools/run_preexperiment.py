"""预实验运行器：检测噪声 + 多方法对比 + 成本与方差统计。

用法（本地规则审计器打通链路）：
    python tools/run_preexperiment.py --split dev --n-docs 10 --provider rule

用法（真实 API 小模型，需先设置环境变量）：
    set AMO_DEID_API_KEY=...
    python tools/run_preexperiment.py --split dev --n-docs 10 --provider api

硬上限：--max-calls 600 --max-cost-cny 3.0，任一触发立即停止并写入部分结果。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid import (  # noqa: E402
    CONFIG_VERSION,
    DeidEngine,
    Detection,
    PolicyConfig,
    RuleAuditor,
    RuleDetector,
    Tier,
    aggregate,
    build_policy,
    compare_methods,
    evaluate_document,
    load_config,
)
from amo_deid.auditor import LLMAuditor, apply_versions, resolve_versions  # noqa: E402
from amo_deid.llm_client import ChatClient  # noqa: E402
from amo_deid.logging_utils import RunLogger, new_run_dir  # noqa: E402
from amo_deid.noise import (  # noqa: E402
    NoiseConfig, inject_noise, injected_fp_spans)
from amo_deid.schema import AUDITOR_VERSION, DETECTOR_VERSION, PROMPT_VERSION  # noqa: E402

DEFAULT_METHODS = ["fixed_typed_mask", "single_op_pseudonymize",
                   "multi_op_no_audit", "amo_deid"]

# 方法级配置覆盖：用于隔离"审计贡献"与"安全网贡献"
METHOD_CONFIG_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "multi_op_no_audit": {"direct_safety_net": False,
                          "quasi_safety_net": False},
    "amo_deid_no_safety_net": {"direct_safety_net": False,
                               "quasi_safety_net": False},
    "amo_deid": {"direct_safety_net": True, "quasi_safety_net": True},
}

# 实验轨道：开关语义与可宣称范围（写入报告，防止跨轨道混算）
TRACKS: Dict[str, Dict[str, Any]] = {
    "operator_selection": {
        "label": "纯算子选择轨道",
        "allow_new_spans": False,
        "allow_fp_correction": False,
        "claim": "只比较同一冻结候选集合上的动作选择；"
                 "不得据此声称审计器能修复漏检或纠正误报。",
    },
    "audit_augmented": {
        "label": "审计增强轨道",
        "allow_new_spans": True,
        "allow_fp_correction": False,
        "claim": "所有方法共享同一初始冻结检测；仅启用审计的方法可提交"
                 "新增候选；直接标识符误报纠正默认关闭，评价的是"
                 "补检增强策略。",
    },
    "ablation_fp_correction": {
        "label": "误报纠正探索性消融轨道",
        "allow_new_spans": True,
        "allow_fp_correction": True,
        "claim": "仅在受控实验内开启直接标识符误报纠正，用于检验其"
                 "正确性与风险；不得作为安全主方法，也不得据此宣称收益。",
    },
}


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus(path: str, split: Optional[str],
                n_docs: int = 0,
                stratified: bool = False,
                corpus_format: str = "internal") -> List[Dict[str, Any]]:
    if corpus_format == "asq":
        from amo_deid.asq_loader import load_asq
        docs = load_asq(path)
        if split and split != "asq":
            raise SystemExit("ASQ 只支持 --split asq")
    else:
        docs = []
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                if split and doc.get("split") != split:
                    continue
                docs.append(doc)
    if not stratified or not n_docs or len(docs) <= n_docs:
        return docs[:n_docs] if n_docs else docs
    # 分层抽样：按 stratum 轮转取样本，保证困难类型都进入小样本实验
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for doc in docs:
        buckets.setdefault(doc.get("stratum", doc.get("template", "")),
                           []).append(doc)
    selected: List[Dict[str, Any]] = []
    index = 0
    keys = sorted(buckets)
    while len(selected) < n_docs:
        added = False
        for key in keys:
            if index < len(buckets[key]) and len(selected) < n_docs:
                selected.append(buckets[key][index])
                added = True
        if not added:
            break
        index += 1
    return sorted(selected, key=lambda d: d["doc_id"])


def detection_quality(docs: Sequence[Dict[str, Any]],
                      frozen: Dict[str, List[Detection]]) -> Dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    fp_by_type: Dict[str, int] = {}
    for doc in docs:
        gold = {(i["start"], i["end"], i["type"]) for i in doc["phi"]}
        predicted = {(d.start, d.end, d.type) for d in frozen[doc["doc_id"]]}
        true_positive += len(gold & predicted)
        false_positive += len(predicted - gold)
        false_negative += len(gold - predicted)
        for item in predicted - gold:
            fp_by_type[item[2]] = fp_by_type.get(item[2], 0) + 1
    precision = true_positive / (true_positive + false_positive) \
        if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) \
        if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) \
        if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": true_positive, "fp": false_positive, "fn": false_negative,
            "fp_by_type": fp_by_type}


def stratify(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """按样本分层汇总关键指标，用于判断方法差异是否集中在困难样本。"""
    buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for record in records:
        stratum = str(record.get("metrics", {}).get("stratum", "unknown"))
        buckets.setdefault(record["method"], {}).setdefault(
            stratum, []).append(record)
    result: Dict[str, Any] = {}
    for method, per_stratum in buckets.items():
        result[method] = {}
        for stratum, items in sorted(per_stratum.items()):
            metrics = [item["metrics"] for item in items]
            leaks = sum(float(m.get("doc_hard_leak", 0.0)) for m in metrics)
            result[method][stratum] = {
                "n": len(items),
                "leak_rate": leaks / len(items),
                "direct_mean": sum(
                    float(m.get("direct_residual_rate", 0.0))
                    for m in metrics) / len(metrics),
                "quasi_mean": sum(
                    float(m.get("quasi_residual_rate", 0.0))
                    for m in metrics) / len(metrics),
                "ie_mean": sum(float(m.get("ie_f1", 0.0))
                               for m in metrics) / len(metrics),
                "hn_mean": sum(
                    float(m.get("hard_negative_alteration_rate", 0.0))
                    for m in metrics) / len(metrics),
                "unsafe": int(sum(
                    int(m.get("unsafe_detected_direct", 0)) for m in metrics)),
            }
    return result


def utility_distribution(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """报告效用指标的离散程度，识别"全部为 1.000"的天花板现象。"""
    out: Dict[str, Any] = {}
    for method in sorted({record["method"] for record in records}):
        items = [r for r in records if r["method"] == method]
        f1_values = sorted({round(float(r["metrics"].get("ie_f1", 0.0)), 4)
                            for r in items})
        clin_values = sorted({
            round(float(r["metrics"].get("clinical_term_recall", 0.0)), 4)
            for r in items})
        out[method] = {
            "ie_f1_distinct": len(f1_values),
            "ie_f1_values": f1_values[:6],
            "clinical_recall_distinct": len(clin_values),
            "clinical_recall_values": clin_values[:6],
            "ie_f1_degenerate": len(f1_values) == 1,
            "clinical_recall_degenerate": len(clin_values) == 1,
            "degenerate": len(f1_values) == 1 and len(clin_values) == 1,
        }
    return out


def trace_pairing(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """比较 C/D 是否收到完全相同的审计响应（按文档逐轮哈希）。"""
    method_c = "amo_deid_no_safety_net"
    method_d = "amo_deid"
    by_method: Dict[str, Dict[str, List[str]]] = {}
    for record in records:
        if record["method"] not in (method_c, method_d):
            continue
        hashes = record.get("metrics", {}).get("audit_trace_hashes", [])
        by_method.setdefault(record["method"], {})[record["doc_id"]] = list(
            hashes)
    if method_c not in by_method or method_d not in by_method:
        return {"available": False}
    docs_c = by_method[method_c]
    docs_d = by_method[method_d]
    common = sorted(set(docs_c) & set(docs_d))
    unequal = [doc for doc in common if docs_c[doc] != docs_d[doc]]
    empty = [doc for doc in common if not docs_c[doc]]
    return {"available": True, "docs_compared": len(common),
            "identical": len(common) - len(unequal),
            "unequal_docs": unequal[:10], "docs_without_trace": empty[:10]}


def fp_correction_quality(records: Sequence[Dict[str, Any]],
                          docs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """核对"误报纠正"是否正确：被 keep 的实体是否其实是金标准 PHI。"""
    gold_by_doc = {
        doc["doc_id"]: {item["text"]: item["type"] for item in doc["phi"]}
        for doc in docs}
    out: Dict[str, Any] = {}
    for method in sorted({record["method"] for record in records}):
        correct: List[Dict[str, Any]] = []
        wrong: List[Dict[str, Any]] = []
        for record in records:
            if record["method"] != method:
                continue
            gold = gold_by_doc.get(record["doc_id"], {})
            for action in record.get("action_log", []):
                if "fp_correction_keep" not in action.get("reason", ""):
                    continue
                surface = action.get("original_text", "")
                entry = {"doc_id": record["doc_id"], "text": surface,
                         "entity_type": action.get("entity_type", ""),
                         "gold_types": [gold[surface]] if surface in gold
                         else []}
                (wrong if surface in gold else correct).append(entry)
        out[method] = {"correct": len(correct), "wrong": len(wrong),
                       "wrong_examples": wrong[:5], "n_corrections":
                       len(correct) + len(wrong)}
    return out


def build_report(payload: Dict[str, Any]) -> str:
    meta = payload["run_meta"]
    summary = payload["summary"]
    lines = ["# AMO-DeID 预实验报告", ""]
    lines.append("由 `tools/run_preexperiment.py` 依据真实运行结果自动生成。")
    lines.append("")
    lines.append("## 实验轨道")
    lines.append("")
    lines.append("- **轨道**: {}（{}）".format(meta.get("track", "-"),
                                        meta.get("track_label", "-")))
    lines.append("- **可宣称范围**: {}".format(meta.get("track_claim", "-")))
    lines.append("")
    lines.append("旧轨道/旧 run 的结果不得与本报告混合计算。")
    lines.append("")
    lines.append("## 运行配置")
    lines.append("")
    for key, value in meta.items():
        lines.append("- **{}**: {}".format(key, value))
    lines.append("")
    lines.append("## 检测（含噪声注入）与金标准对比")
    lines.append("")
    det = payload["detection_quality"]
    lines.append("P={:.3f} R={:.3f} F1={:.3f}（TP={} FP={} FN={}）".format(
        det["precision"], det["recall"], det["f1"], det["tp"], det["fp"],
        det["fn"]))
    lines.append("")
    lines.append("## 方法对比（文档级均值 ± 样本标准差）")
    lines.append("")
    lines.append("| method | n | 高风险泄露率 (95%CI) | 检测内泄露 | 直接残留 | "
                 "准标识符残留 | IE F1 | 临床保留 | 困难负样本被改 | "
                 "不安全终态 | 调用/篇 | 拦截 | 错误率 |")
    lines.append("|" + "---|" * 13)
    for method, e in summary.items():
        unsafe = "{} / {}（出现级残留 {}）".format(
            e["unsafe_detected_direct_total"], e["detected_direct_total"],
            e["unsafe_surface_total"])
        lines.append(
            "| {} | {} | {:.3f} ({:.3f}-{:.3f}) | {:.3f}±{:.3f} | "
            "{:.3f}±{:.3f} | {:.3f}±{:.3f} | {:.3f}±{:.3f} | "
            "{:.3f}±{:.3f} | {:.3f}±{:.3f} | {} | {:.2f} | {} | {:.3f} |".format(
                method, e["n_docs"], e["doc_hard_leak_rate"],
                e["doc_hard_leak_ci_low"], e["doc_hard_leak_ci_high"],
                e["detected_direct_leak_rate_mean"],
                e["detected_direct_leak_rate_std"],
                e["direct_residual_rate_mean"], e["direct_residual_rate_std"],
                e["quasi_residual_rate_mean"], e["quasi_residual_rate_std"],
                e["ie_f1_mean"], e["ie_f1_std"],
                e["clinical_term_recall_mean"], e["clinical_term_recall_std"],
                e["hard_negative_alteration_rate_mean"],
                e["hard_negative_alteration_rate_std"],
                unsafe, e["llm_calls_mean"],
                e["blocked_actions_total"], e["error_rate"]))
    lines.append("")
    lines.append("## 成本")
    lines.append("")
    cost = payload["cost"]
    lines.append("- API 调用次数：{}".format(cost["calls"]))
    lines.append("- 输入 / 输出 token：{} / {}".format(
        cost["prompt_tokens"], cost["completion_tokens"]))
    lines.append("- 累计费用（人民币）：{:.4f}".format(cost["cost_cny"]))
    lines.append("- 单篇平均费用：{:.5f}".format(cost["cost_per_doc"]))
    lines.append("")
    lines.append("## 与基线差值（点估计）")
    lines.append("")
    for baseline, diffs in payload["comparisons"].items():
        lines.append("### AMO-DeID vs {}".format(baseline))
        lines.append("")
        lines.append("| metric | baseline | amo_deid | delta |")
        lines.append("|---|---|---|---|")
        for metric, values in diffs.items():
            lines.append("| {} | {:.4f} | {:.4f} | {:+.4f} |".format(
                metric, values["baseline"], values["target"],
                values["delta"]))
        lines.append("")
    failures = payload["failures"]
    lines.append("## 机制能力检查（审计器能否产生增量）")
    lines.append("")
    lines.append("| method | 新增候选 提出/接受 | 拒绝(invalid/overlap/dup/out_of_scope) | 误报纠正 | 高危keep被锁 | 无合法动作(not_released) |")
    lines.append("|---|---|---|---|---|---|")
    for method, e in summary.items():
        lines.append("| {} | {} / {} | {}/{}/{}/{} | {} | {} | {} |".format(
            method, e.get("new_span_proposed_total", 0),
            e.get("new_span_accepted_total", 0),
            e.get("new_span_invalid_span_total", 0),
            e.get("new_span_overlap_rejected_total", 0),
            e.get("new_span_duplicate_rejected_total", 0),
            e.get("new_span_out_of_scope_total", 0),
            e.get("fp_corrections_total", 0),
            e.get("high_risk_locked_keep_total", 0),
            e.get("not_released_total", 0)))
    lines.append("")
    quality = payload["detection_quality"]
    lines.append("检测误报共 {} 个，按类型：{}".format(
        quality["fp"], quality.get("fp_by_type", {})))
    lines.append("")
    lines.append("## 共享审计轨迹（C/D 配对消融）")
    lines.append("")
    pairing = payload.get("trace_pairing", {})
    if not pairing.get("available"):
        lines.append("本次运行未包含 C（amo_deid_no_safety_net）与 D 两种方法，"
                     "或未启用共享轨迹，无法做配对归因。")
    else:
        lines.append("- 逐文档比较 C vs D 每轮审计响应哈希：{} 篇中 {} 篇完全一致".format(
            pairing["docs_compared"], pairing["identical"]))
        if pairing["unequal_docs"]:
            lines.append("- 不一致文档（需排查）：{}".format(
                pairing["unequal_docs"]))
        if pairing["docs_without_trace"]:
            lines.append("- 无轨迹文档：{}".format(
                pairing["docs_without_trace"]))
        lines.append("- 共享轨迹下 C/D 的唯一差异应为 direct_safety_net 与 "
                     "quasi_safety_net。")
    lines.append("")
    lines.append("## 非 PHI 片段覆盖（困难负样本 / 注入误检 / 临床要素）")
    lines.append("| method | 困难负样本被改 | 注入误检被改 | 临床要素保留 |")
    lines.append("|---|---|---|---|")
    for method, e in summary.items():
        lines.append("| {} | {:.3f} | {}/{} | {:.3f} |".format(
            method, e.get("hard_negative_alteration_rate_mean", 0.0),
            e.get("injected_fp_altered_total", 0),
            e.get("injected_fp_total", 0),
            e.get("clinical_term_recall_mean", 0.0)))
    lines.append("")
    lines.append("说明：困难负样本来自金标准预定义片段；注入误检来自噪声模型"
                 "（按文本正则确定性生成，非金标准）；两者不能互相替代。")
    lines.append("")
    lines.append("## 误报纠正正确性")
    lines.append("")
    lines.append("| method | 纠正次数 | 正确（确非金标准PHI） | 错误（其实是金标准PHI） | 错误示例 |")
    lines.append("|---|---|---|---|---|")
    for method, entry in payload.get("fp_correction_quality", {}).items():
        examples = "; ".join(
            "{}:{}".format(item["doc_id"], item["text"])
            for item in entry["wrong_examples"]) or "-"
        lines.append("| {} | {} | {} | {} | {} |".format(
            method, entry["n_corrections"], entry["correct"],
            entry["wrong"], examples))
    lines.append("")
    lines.append("## 停止原因分布")
    lines.append("")
    for method, reasons in payload["stop_reasons"].items():
        lines.append("- **{}**: {}".format(
            method, ", ".join("{}={}".format(k or "(空)", v)
                              for k, v in sorted(reasons.items()))))
    lines.append("")
    lines.append("## 分层次结果（困难样本 vs 普通样本）")
    lines.append("")
    lines.append("| method | stratum | n | 泄露率 | 直接残留 | 准标识符 | IE F1 | 困难负样本被改 | 不安全 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for method, strata in payload["strata_summary"].items():
        for stratum, e in strata.items():
            lines.append(
                "| {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | "
                "{:.3f} | {} |".format(
                    method, stratum, e["n"], e["leak_rate"], e["direct_mean"],
                    e["quasi_mean"], e["ie_mean"], e["hn_mean"], e["unsafe"]))
    lines.append("")
    lines.append("## 效用指标分布")
    lines.append("")
    for method, e in payload["utility_distribution"].items():
        lines.append("- **{}**: IE F1 取值 {} 种 {}；临床保留 {} 种 {}".format(
            method, e["ie_f1_distinct"], e["ie_f1_values"],
            e["clinical_recall_distinct"], e["clinical_recall_values"]))
    degenerate_clin = [m for m, e in payload["utility_distribution"].items()
                       if e.get("clinical_recall_degenerate")]
    degenerate_f1 = [m for m, e in payload["utility_distribution"].items()
                     if e.get("ie_f1_degenerate")]
    if degenerate_clin or degenerate_f1:
        lines.append("")
        parts = []
        if degenerate_clin:
            parts.append("临床要素保留在全部样本上恒为同一值（{}）".format(
                "、".join(degenerate_clin)))
        if degenerate_f1:
            parts.append("IE F1 在全部样本上恒为同一值（{}）".format(
                "、".join(degenerate_f1)))
        lines.append("> 注意：{}。当前代理效用指标**无法区分方法**，"
                     "不得表述为\"完全保持效用\"。".format("；".join(parts)))
    lines.append("")
    lines.append("## 失败与异常样本（{} 条）".format(len(failures)))
    lines.append("")
    if failures:
        for item in failures[:40]:
            lines.append("- `{}` / {}: status={} stop={} error={}".format(
                item["doc_id"], item["method"], item["status"],
                item["stop_reason"], item["error"][:160]))
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("## 解释边界")
    lines.append("")
    for note in payload["limitations"]:
        lines.append("- {}".format(note))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="AMO-DeID 预实验")
    parser.add_argument("--corpus", default="data/pre/pre_corpus.jsonl")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--n-docs", type=int, default=0)
    parser.add_argument("--tier", default="L2")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--config", default="configs/dev_L2.json")
    parser.add_argument("--provider", choices=["rule", "api", "none"],
                        default="rule")
    parser.add_argument("--replay-run", default="",
                        help="回放历史运行中 amo_deid 的模型决策（不调用模型）")
    parser.add_argument("--frozen", default="",
                        help="复用历史 frozen_detections.jsonl，保证检测输入完全相同")
    parser.add_argument("--model", default="")
    parser.add_argument("--methods", default="")
    parser.add_argument("--max-calls", type=int, default=600)
    parser.add_argument("--max-cost-cny", type=float, default=3.0)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--det-fp", type=float, default=0.15)
    parser.add_argument("--det-fn", type=float, default=0.10)
    parser.add_argument("--api-timeout", type=float, default=60.0)
    parser.add_argument("--price-in", type=float, default=1.0,
                        help="输入单价（人民币/百万 token）")
    parser.add_argument("--price-out", type=float, default=4.0,
                        help="输出单价（人民币/百万 token）")
    parser.add_argument("--max-consecutive-audit-failures", type=int, default=3)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-name", default="preexperiment")
    parser.add_argument("--sample-stratified", action="store_true",
                        help="按 stratum 分层抽样，保证困难类型进入小样本实验")
    parser.add_argument("--track", default="audit_augmented",
                        choices=sorted(TRACKS),
                        help="实验轨道：operator_selection 关闭新增span/误报纠正，"
                             "audit_augmented 仅对审计方法开启")
    parser.add_argument("--corpus-format", default="internal",
                        choices=["internal", "asq"],
                        help="asq: 以只读方式加载 ASQ-PHI 并做类型映射")
    parser.add_argument("--detector", default="rule", choices=["rule", "ner"],
                        help="ner: 使用冻结真实 NER 模型（需要 torch 环境）")
    parser.add_argument("--detector-model",
                        default="models/obi__deid_roberta_i2b2")
    parser.add_argument("--shared-audit-trace", action="store_true",
                        help="C/D 配对消融：同一文档同一轮只生成一份审计响应并复用")
    args = parser.parse_args()

    config: PolicyConfig = load_config(args.config if args.config else None)
    config.max_rounds = args.max_rounds
    config.max_llm_calls = args.max_rounds
    tier = Tier.parse(args.tier)
    docs = load_corpus(args.corpus, args.split or None, args.n_docs,
                       getattr(args, "sample_stratified", False),
                       corpus_format=args.corpus_format)
    if not docs:
        raise SystemExit("没有匹配文档，请检查 --corpus/--split/--n-docs")

    methods = ([m.strip() for m in args.methods.split(",") if m.strip()]
               if args.methods else list(DEFAULT_METHODS))

    client = None
    auditor = None
    if args.provider == "api":
        client = ChatClient(
            model=args.model or None, max_calls=args.max_calls,
            max_cost_cny=args.max_cost_cny, timeout=args.api_timeout,
            price_in=args.price_in, price_out=args.price_out)
        ok, message = client.preflight()
        if not ok:
            raise SystemExit("API 预检失败：{}".format(message))
        auditor = LLMAuditor(client)
    elif args.provider == "rule":
        auditor = RuleAuditor()

    if args.replay_run:
        from amo_deid.auditor import ReplayAuditor, build_replay_decisions
        old_records = [r for r in load_jsonl(
            os.path.join(args.replay_run, "records.jsonl"))
            if r["method"] == "amo_deid"]
        if not old_records:
            raise SystemExit("回放运行中没有 amo_deid 记录：{}".format(
                args.replay_run))
        auditor = ReplayAuditor(build_replay_decisions(old_records))

    if args.detector == "ner":
        from amo_deid.ner_adapters import NERDeidDetector
        detector = NERDeidDetector(args.detector_model)
        detector_version = detector.version
        from amo_deid.ner_adapters import model_fingerprint
        detector_version = "{}@{}".format(
            detector.version, model_fingerprint(args.detector_model))
    else:
        detector = RuleDetector()
        detector_version = DETECTOR_VERSION
    noise = NoiseConfig(fp_rate=args.det_fp, fn_rate=args.det_fn,
                        seed=args.seed)
    if args.frozen:
        from amo_deid.detector import load_frozen
        loaded = load_frozen(args.frozen)
        missing = [doc["doc_id"] for doc in docs
                   if doc["doc_id"] not in loaded]
        if missing:
            raise SystemExit("冻结检测文件缺少文档：{}".format(missing[:3]))
        frozen: Dict[str, List[Detection]] = {
            doc["doc_id"]: loaded[doc["doc_id"]] for doc in docs}
        frozen_source = args.frozen
    else:
        frozen = {}
        for doc in docs:
            frozen[doc["doc_id"]] = inject_noise(
                doc["doc_id"], doc["text"], detector.detect(doc["text"]),
                noise)
        frozen_source = "computed"

    run_dir = new_run_dir(args.runs_dir, args.run_name)
    run_id = os.path.basename(run_dir)
    trace_store = None
    if args.shared_audit_trace and isinstance(auditor, LLMAuditor):
        from amo_deid.auditor import AuditTraceStore
        trace_store = AuditTraceStore(
            os.path.join(run_dir, "audit_trace.jsonl"))
        auditor.trace_store = trace_store
    with open(os.path.join(run_dir, "frozen_detections.jsonl"), "w",
              encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps({
                "doc_id": doc["doc_id"],
                "detector_version": detector_version,
                "noise": noise.__dict__,
                "detections": [d.to_dict() for d in frozen[doc["doc_id"]]],
            }, ensure_ascii=False) + "\n")

    engine = DeidEngine(config)
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    truncated = False
    stop_reason = ""
    consecutive_failures = 0

    with RunLogger(run_dir, run_id) as logger:
        for method in methods:
            if truncated:
                break
            for doc in docs:
                policy = build_policy(method, auditor=auditor)
                method_config = copy.deepcopy(config)
                for key, value in METHOD_CONFIG_OVERRIDES.get(
                        method, {}).items():
                    setattr(method_config, key, value)
                track = TRACKS[args.track]
                # 轨道开关：纯算子选择轨道对所有方法一律关闭审计增强能力
                method_config.allow_new_spans = bool(
                    track["allow_new_spans"] and policy.uses_audit)
                method_config.allow_fp_correction = bool(
                    track["allow_fp_correction"] and policy.uses_audit)
                enforce = method != "amo_deid_no_guardrail"
                before_calls = client.usage.calls if client else 0
                before_cost = client.usage.cost_cny if client else 0.0
                result = engine.run_document(
                    doc_id=doc["doc_id"], text=doc["text"],
                    detections=frozen[doc["doc_id"]], policy=policy,
                    tier=tier, policy_name=method, split=doc["split"],
                    seed=args.seed, enforce_guardrail=enforce,
                    config=method_config,
                    metadata={"template": doc.get("template",
                                              doc.get("stratum", "")),
                              "vp_id": doc["vp_id"]})
                gold = {"phi": doc["phi"],
                        "hard_negatives": doc["hard_negatives"],
                        "clinical_terms": doc["clinical_terms"]}
                apply_versions(result, auditor)
                result.metrics["stratum"] = doc.get("stratum",
                                                    doc.get("template", ""))
                result.metrics["difficulty"] = doc.get("difficulty", "normal")
                injected = injected_fp_spans(
                    doc["doc_id"], doc["text"], frozen[doc["doc_id"]], noise)
                result.metrics.update(
                    evaluate_document(
                        doc["text"], result.text_out, gold,
                        detected_spans=[(d.start, d.end)
                                        for d in frozen[doc["doc_id"]]],
                        injected_fp_surfaces=[d.text for d in injected]))
                if client:
                    result.metrics["api_calls"] = (
                        client.usage.calls - before_calls)
                    result.metrics["api_cost_cny"] = round(
                        client.usage.cost_cny - before_cost, 6)
                logger.log(result)
                record = result.to_public_dict()
                records.append(record)
                if result.status != "ok":
                    failures.append({
                        "doc_id": result.doc_id, "method": method,
                        "status": result.status,
                        "stop_reason": result.metrics.get("stop_reason", ""),
                        "error": result.error})
                if result.metrics.get("stop_reason") == "audit_failed":
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                if consecutive_failures >= args.max_consecutive_audit_failures:
                    truncated = True
                    stop_reason = "audit_transport_failure"
                    break
                if result.metrics.get("stop_reason") == "budget_exhausted":
                    truncated = True
                    stop_reason = "api_budget_exhausted"
                    break
                if client and (client.usage.calls >= args.max_calls
                               or client.usage.cost_cny >= args.max_cost_cny):
                    truncated = True
                    stop_reason = "api_cap_reached"
                    break

        summary = aggregate(records)
        api_calls_zero = bool(
            args.provider == "api"
            and (client is None or client.usage.calls <= 0))
        comparisons = {
            baseline: compare_methods(summary, baseline, "amo_deid")
            for baseline in ("fixed_typed_mask", "single_op_pseudonymize",
                             "multi_op_no_audit")
            if baseline in summary and "amo_deid" in summary
        }
        usage = client.usage.as_dict() if client else {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "cost_cny": 0.0}
        n_docs_run = len({r["doc_id"] for r in records}) or 1
        cost = dict(usage)
        cost["cost_per_doc"] = round(usage["cost_cny"] / n_docs_run, 6)

        limitations = [
            ("本结果为 ASQ-PHI 独立压力测试（只读适配，未参与生成/调参/"
             "提示词优化）。" if args.corpus_format == "asq" else
             "本结果为自建全合成数据，ASQ-PHI 保持冻结，未参与生成/调参/提示词优化。"),
            "检测器为词典型代理并注入 {:.0%} 误检 / {:.0%} 漏检噪声，"
            "检测性能不作为研究结论。".format(args.det_fp, args.det_fn),
            "下游效用为词典代理抽取器，非真实医学信息抽取模型。",
            "若 provider=rule，审计器为规则替身，结果不能作为 H1/H3 证据。",
        ]
        if truncated:
            limitations.append(
                "运行因达到预设上限（{}）提前停止，结果仅覆盖已完成的样本。".format(
                    stop_reason))

        version_meta = resolve_versions(auditor)
        run_meta = {
            "run_id": run_id, "corpus": args.corpus,
            "split": args.split or "all", "n_docs_requested": len(docs),
            "n_docs_completed": len({r["doc_id"] for r in records}),
            "tier": tier.value, "seed": args.seed, "provider": args.provider,
            "model": (client.model if client else "rule-auditor"),
            "replay_run": args.replay_run or "-",
            "frozen_source": frozen_source,
            "methods": methods, "max_rounds": config.max_rounds,
            "method_switch_matrix": {
                method: METHOD_CONFIG_OVERRIDES.get(method, {})
                for method in methods},
            "sample_stratified": bool(args.sample_stratified),
            "track": args.track,
            "track_label": TRACKS[args.track]["label"],
            "track_claim": TRACKS[args.track]["claim"],
            "track_switches": {
                "allow_new_spans": TRACKS[args.track]["allow_new_spans"],
                "allow_fp_correction": TRACKS[args.track][
                    "allow_fp_correction"]},
            "corpus_version": (docs[0].get("corpus_version", "unknown")
                               if docs else "unknown"),
            "corpus_sha256": _file_sha256(args.corpus),
            "shared_audit_trace": bool(args.shared_audit_trace),
            "audit_trace_summary": (trace_store.summary()
                                    if trace_store else {}),
            "det_noise_fp": args.det_fp, "det_noise_fn": args.det_fn,
            "max_calls": args.max_calls, "max_cost_cny": args.max_cost_cny,
            "config_version": CONFIG_VERSION,
            "prompt_version": version_meta["prompt_version"],
            "detector_version": detector_version,
            "auditor_version": version_meta["auditor_version"],
            "truncated": truncated, "stop_reason": stop_reason,
        }
        stops: Dict[str, Dict[str, int]] = {}
        for record in records:
            reason = str(record.get("metrics", {}).get("stop_reason", ""))
            stops.setdefault(record["method"], {})
            stops[record["method"]][reason] = stops[record["method"]].get(
                reason, 0) + 1
        payload = {
            "run_meta": run_meta, "summary": summary,
            "comparisons": comparisons, "cost": cost,
            "strata_summary": stratify(records),
            "utility_distribution": utility_distribution(records),
            "trace_pairing": trace_pairing(records),
            "fp_correction_quality": fp_correction_quality(records, docs),
            "stop_reasons": stops,
            "detection_quality": detection_quality(docs, frozen),
            "failures": failures, "limitations": limitations,
        }
        logger.write_summary(payload)
        logger.write_summary({"policy_config": config.to_dict()},
                             "config_snapshot.json")
        report = build_report(payload)
        with open(os.path.join(run_dir, "report.md"), "w",
                  encoding="utf-8") as handle:
            handle.write(report)

    print(report)
    print("运行目录：{}".format(run_dir))
    if api_calls_zero:
        print("错误：真实 API 运行未产生任何调用（calls=0），"
              "本次结果不可用于归因结论。")
        sys.exit(2)


if __name__ == "__main__":
    main()
