"""在冻结的 TAB 50 篇 dev 冒烟样本上运行本地规则检测器 A，
并用官方 evaluation.py 计算掩码 recall / precision / F1（无 API）。

结果写入 analysis/tab_smoke50_local_rule_eval.json / .md。
本脚本不读取 TAB test 划分，不调用 API，不修改类型映射或规则检测器。
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid.tab_detector import (TAB_RULE_DETECTOR_VERSION,  # noqa: E402
                                   TabRuleDetector,
                                   detections_to_masked_spans)
from amo_deid.tab_loader import (TAB_VERSION, get_type_mapper,  # noqa: E402
                                 load_tab)
from amo_deid.tab_official_eval import TabOfficialEvaluator  # noqa: E402

DEFAULT_CONFIG = os.path.join("configs", "tab_smoke50_dev.json")
DEFAULT_OUT_BASE = os.path.join("analysis", "tab_smoke50_local_rule_eval")
DEV_PATH = os.path.join("data", "TAB_repo", "echr_dev.json")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="TAB 50 篇本地检测器官方评价")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--dev", default=DEV_PATH)
    parser.add_argument("--out-base", default=DEFAULT_OUT_BASE)
    parser.add_argument("--detector", choices=["rule", "presidio"],
                        default="rule",
                        help="rule: 规则基线 A；presidio: 敏感性对照 B")
    parser.add_argument("--spacy-model", default="en_core_web_md")
    args = parser.parse_args()

    json_out = args.out_base + ".json"
    md_out = args.out_base + ".md"
    if os.path.exists(json_out):
        print("结果已存在，拒绝静默覆盖：", json_out)
        raise SystemExit(2)
    with open(args.config, "r", encoding="utf-8") as handle:
        frozen = json.load(handle)
    doc_ids = [entry["doc_id"] for entry in frozen["documents"]]
    docs = load_tab(args.dev, doc_ids=doc_ids)
    docs_by_id = {doc["doc_id"]: doc for doc in docs}
    if args.detector == "presidio":
        from amo_deid.presidio_detector import PresidioDetector
        detector = PresidioDetector(model_name=args.spacy_model)
        detector_version = detector.version
        detector_metadata = detector.metadata()
        method_name = "presidio_sensitivity_control_masks_all_detections"
    else:
        detector = TabRuleDetector()
        detector_version = TAB_RULE_DETECTOR_VERSION
        detector_metadata = {"detector_version": detector_version}
        method_name = "rule_detector_baseline_A_masks_all_detections"
    frozen_hashes = {
        entry["doc_id"]: entry["text_sha256"]
        for entry in frozen["documents"]
    }
    spans_by_doc: Dict[str, List[Tuple[int, int]]] = {}
    detected_type_counts: Dict[str, int] = {}
    total_detections = 0
    for doc_id in doc_ids:
        doc = docs_by_id[doc_id]
        if doc["text_sha256"] != frozen_hashes[doc_id]:
            raise ValueError("冻结样本文本哈希不一致：{}".format(doc_id))
        detections = detector.detect(doc["text"])
        spans_by_doc[doc_id] = detections_to_masked_spans(detections)
        total_detections += len(detections)
        for item in detections:
            detected_type_counts[item.type] = (
                detected_type_counts.get(item.type, 0) + 1)

    with TabOfficialEvaluator(args.dev, doc_ids=doc_ids) as evaluator:
        official = evaluator.evaluate(spans_by_doc)

    result = {
        "schema_version": "tab-smoke50-local-rule-eval-v1",
        "generated_at": datetime.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "frozen_config": args.config,
        "frozen_config_sha256": sha256_file(args.config),
        "dataset_version": TAB_VERSION,
        "split": "dev",
        "n_docs": len(doc_ids),
        "method": method_name,
        "detector_version": detector_version,
        "detector_metadata": detector_metadata,
        "type_map_version": get_type_mapper().version,
        "total_detections": total_detections,
        "detected_type_counts": detected_type_counts,
        "official_evaluation": official["measures"],
        "official_backend": official["backend"],
        "note": (
            "本地检测器（{}）在冻结 50 篇 dev 冒烟样本上的掩码工作点；"
            "未做阈值/映射/提示词调整；official_backend 记录官方 "
            "evaluation.py 是否使用真实 spaCy 后端。".format(args.detector)
        ),
    }
    with open(json_out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    measures = result["official_evaluation"]
    lines = [
        "# TAB 50 篇 dev 本地规则基线 A 官方评价（自动生成）",
        "",
        "- 冻结清单：`{}`（SHA256 `{}`）".format(
            args.config, result["frozen_config_sha256"]),
        "- 检测器：`{}`（{}，掩码全部检出 span）".format(
            detector_version,
            "规则基线 A" if args.detector == "rule" else "Presidio 敏感性对照 B"),
        "- 类型映射：`{}`".format(result["type_map_version"]),
        "- 官方评价后端：`{}`；shims={}".format(
            official["backend"]["module_path"],
            official["backend"]["shims_used"]),
        "- 本次为本地无 API 工程冒烟，结果无论好坏均保留，不用于调整映射或提示词。",
        "",
        "| 官方指标 | 值 |",
        "|---|---:|",
        "| token_recall | {} |".format(measures.get("token_recall")),
        "| mention_recall | {} |".format(measures.get("mention_recall")),
        "| recall_all_entities | {} |".format(
            measures.get("recall_all_entities")),
        "| recall_direct_entities | {} |".format(
            measures.get("recall_direct_entities")),
        "| recall_quasi_entities | {} |".format(
            measures.get("recall_quasi_entities")),
        "| token_precision | {} |".format(measures.get("token_precision")),
        "| mention_precision | {} |".format(
            measures.get("mention_precision")),
        "| token_f1 | {} |".format(measures.get("token_f1")),
        "",
        "按实体类型的 token recall：",
        "",
        "| entity_type | token_recall |",
        "|---|---:|",
    ]
    for entity_type, value in sorted(
            measures.get("token_recall_by_type", {}).items()):
        lines.append("| {} | {} |".format(entity_type, value))
    lines.extend([
        "",
        "- 检出实体总数：{}（均值 {:.2f}/篇）".format(
            total_detections, total_detections / len(doc_ids)),
        "- 检出类型分布：`{}`".format(
            json.dumps(detected_type_counts, ensure_ascii=False)),
        "",
    ])
    with open(md_out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("wrote", json_out, md_out)
    print("measures", json.dumps(measures, ensure_ascii=False))


if __name__ == "__main__":
    main()
