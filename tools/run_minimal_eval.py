"""最小端到端评价：冻结检测 -> 多方法处理 -> 指标汇总 -> 报告。

用法：
    python tools/run_minimal_eval.py --split dev --tier L2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from amo_deid.auditor import apply_versions  # noqa: E402
from amo_deid.lexicon import clinical_terms_in_text  # noqa: E402
from amo_deid.logging_utils import RunLogger, new_run_dir, write_json  # noqa: E402
from amo_deid.policy import ALL_METHOD_NAMES  # noqa: E402
from amo_deid.schema import AUDITOR_VERSION, DETECTOR_VERSION, PROMPT_VERSION  # noqa: E402


def load_corpus(path: str, split: Optional[str]) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            if split and doc.get("split") != split:
                continue
            docs.append(doc)
    return docs


def detection_quality(
    docs: Sequence[Dict[str, Any]],
    frozen: Dict[str, List[Detection]],
) -> Dict[str, Any]:
    """检测器与金标准的实体级对比（仅用于透明报告，不参与策略）。"""
    per_type: Dict[str, Dict[str, Any]] = {}
    true_positive = false_positive = false_negative = 0
    for doc in docs:
        gold = {(item["start"], item["end"], item["type"])
                for item in doc["phi"]}
        predicted = {(d.start, d.end, d.type) for d in frozen[doc["doc_id"]]}
        true_positive += len(gold & predicted)
        false_positive += len(predicted - gold)
        false_negative += len(gold - predicted)
        for key in gold | predicted:
            entry = per_type.setdefault(
                key[2], {"tp": 0, "fp": 0, "fn": 0})
            if key in gold and key in predicted:
                entry["tp"] += 1
            elif key in predicted:
                entry["fp"] += 1
            else:
                entry["fn"] += 1

    for entry in per_type.values():
        tp, fp, fn = entry["tp"], entry["fp"], entry["fn"]
        entry["precision"] = tp / (tp + fp) if tp + fp else 0.0
        entry["recall"] = tp / (tp + fn) if tp + fn else 0.0
    precision = (true_positive / (true_positive + false_positive)
                 if true_positive + false_positive else 0.0)
    recall = (true_positive / (true_positive + false_negative)
              if true_positive + false_negative else 0.0)
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "tp": true_positive, "fp": false_positive, "fn": false_negative,
        "per_type": per_type,
        "note": "词典型代理检测器，仅用于打通链路；检测质量不是研究变量。",
    }


def build_report(
    summary: Dict[str, Any],
    comparisons: Dict[str, Any],
    detection: Dict[str, Any],
    run_meta: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# AMO-DeID 最小端到端评价（原型阶段）")
    lines.append("")
    lines.append("本报告由 `tools/run_minimal_eval.py` 依据真实运行结果自动生成。")
    lines.append("")
    lines.append("## 运行配置")
    lines.append("")
    for key, value in run_meta.items():
        lines.append("- **{}**: {}".format(key, value))
    lines.append("")
    lines.append("## 检测器与金标准对比（透明性报告）")
    lines.append("")
    lines.append(
        "entity-level P={:.3f} R={:.3f} F1={:.3f}（TP={} FP={} FN={}）".format(
            detection["entity_precision"], detection["entity_recall"],
            detection["entity_f1"], detection["tp"], detection["fp"],
            detection["fn"]))
    lines.append("")
    lines.append("## 方法对比（文档级均值）")
    lines.append("")
    header = ("| method | n | 高风险泄露率 (95%CI) | 直接标识符残留 | "
              "准标识符残留 | IE F1 | 临床要素保留 | 困难负样本被改 | "
              "调用/篇 | 耗时ms | 护栏拦截 | 错误率 |")
    lines.append(header)
    lines.append("|" + "---|" * 12)
    for method, entry in summary.items():
        lines.append(
            "| {} | {} | {:.3f} ({:.3f}-{:.3f}) | {:.3f} | {:.3f} | "
            "{:.3f} | {:.3f} | {:.3f} | {:.2f} | {:.1f} | {} | {:.3f} |".format(
                method, entry["n_docs"],
                entry["doc_hard_leak_rate"], entry["doc_hard_leak_ci_low"],
                entry["doc_hard_leak_ci_high"],
                entry["direct_residual_rate_mean"],
                entry["quasi_residual_rate_mean"],
                entry["ie_f1_mean"], entry["clinical_term_recall_mean"],
                entry["hard_negative_alteration_rate_mean"],
                entry["llm_calls_mean"], entry["latency_ms_mean"],
                entry["blocked_actions_total"], entry["error_rate"]))
    lines.append("")
    lines.append("## 与基线的配对差值（仅点估计，未做显著性检验）")
    lines.append("")
    for baseline, diffs in comparisons.items():
        lines.append("### AMO-DeID vs {}".format(baseline))
        lines.append("")
        lines.append("| metric | baseline | amo_deid | delta |")
        lines.append("|---|---|---|---|")
        for metric, values in diffs.items():
            lines.append("| {} | {:.4f} | {:.4f} | {:+.4f} |".format(
                metric, values["baseline"], values["target"],
                values["delta"]))
        lines.append("")
    lines.append("## 解释边界")
    lines.append("")
    lines.append("- 审计器当前为 `{}` 的确定性替身，用于验证链路与序贯控制，"
                 "**不能**作为 AMO-DeID 相对基线有效的证据。".format(
                     AUDITOR_VERSION))
    lines.append("- 下游任务效用由词典代理抽取器实现，仅用于流程验证。")
    lines.append("- 本结果全部来自自建全合成开发集，未使用 ASQ-PHI，"
                 "不得外推为临床真实环境表现。")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="AMO-DeID 最小端到端评价")
    parser.add_argument("--corpus", default="data/dev/dev_corpus.jsonl")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--tier", default="L2")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--config", default=None, help="可选 JSON 配置路径")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-name", default="minimal_eval")
    parser.add_argument("--methods", default="", help="逗号分隔的方法子集")
    args = parser.parse_args()

    config: PolicyConfig = load_config(args.config)
    tier = Tier.parse(args.tier)
    docs = load_corpus(args.corpus, args.split if args.split else None)
    if not docs:
        raise SystemExit("没有匹配的文档，请检查 --corpus/--split")

    run_dir = new_run_dir(args.runs_dir, args.run_name)
    run_id = os.path.basename(run_dir)

    detector = RuleDetector()
    frozen: Dict[str, List[Detection]] = {
        doc["doc_id"]: detector.detect(doc["text"]) for doc in docs}

    frozen_path = os.path.join(run_dir, "frozen_detections.jsonl")
    with open(frozen_path, "w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps({
                "doc_id": doc["doc_id"],
                "detector_version": DETECTOR_VERSION,
                "detections": [d.to_dict() for d in frozen[doc["doc_id"]]],
            }, ensure_ascii=False) + "\n")

    methods = ([m.strip() for m in args.methods.split(",") if m.strip()]
               if args.methods else list(ALL_METHOD_NAMES))

    engine = DeidEngine(config)
    auditor = RuleAuditor()
    records: List[Dict[str, Any]] = []
    summary_input: List[Dict[str, Any]] = []

    with RunLogger(run_dir, run_id) as logger:
        for method in methods:
            for doc in docs:
                policy = build_policy(method, auditor=auditor)
                enforce = method != "amo_deid_no_guardrail"
                result = engine.run_document(
                    doc_id=doc["doc_id"],
                    text=doc["text"],
                    detections=frozen[doc["doc_id"]],
                    policy=policy,
                    tier=tier,
                    policy_name=method,
                    split=doc["split"],
                    seed=args.seed,
                    enforce_guardrail=enforce,
                    metadata={"template": doc["template"], "vp_id": doc["vp_id"]},
                )
                gold = {
                    "phi": doc["phi"],
                    "hard_negatives": doc["hard_negatives"],
                    "clinical_terms": doc["clinical_terms"],
                }
                result.metrics.update(
                    evaluate_document(doc["text"], result.text_out, gold))
                apply_versions(result, auditor)
                logger.log(result)
                record = result.to_public_dict()
                summary_input.append(record)
                records.append(record)

        summary = aggregate(summary_input)
        comparisons = {
            baseline: compare_methods(summary, baseline, "amo_deid")
            for baseline in ("fixed_typed_mask", "single_op_pseudonymize",
                             "multi_op_no_audit")
            if baseline in summary and "amo_deid" in summary
        }
        detection = detection_quality(docs, frozen)

        run_meta = {
            "run_id": run_id,
            "corpus": args.corpus,
            "split": args.split or "all",
            "n_docs": len(docs),
            "tier": tier.value,
            "seed": args.seed,
            "config_version": CONFIG_VERSION,
            "prompt_version": PROMPT_VERSION,
            "detector_version": DETECTOR_VERSION,
            "auditor_version": AUDITOR_VERSION,
            "max_rounds": config.max_rounds,
            "max_llm_calls": config.max_llm_calls,
            "methods": methods,
        }
        payload = {
            "run_meta": run_meta,
            "summary": summary,
            "comparisons": comparisons,
            "detection_quality": detection,
        }
        logger.write_summary(payload)
        logger.write_summary({"methods": methods, "policy_config":
                              config.to_dict()}, "config_snapshot.json")
        report = build_report(summary, comparisons, detection, run_meta)
        report_path = os.path.join(run_dir, "report.md")
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write(report)

    print(report)
    print("运行目录：{}".format(run_dir))


if __name__ == "__main__":
    main()
