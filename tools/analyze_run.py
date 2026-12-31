"""逐文档/逐实体审阅工具：检测公平性、动作轨迹、不安全终态与停止原因。

用法：
    python tools/analyze_run.py --run runs/<run_id> --method amo_deid
输出：
    <run>/analysis_<method>.csv   逐实体动作表
    <run>/analysis_<method>.md    摘要（检测哈希一致性、停止原因、不安全清单）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DIRECT_TYPES = {"NAME", "MRN", "SSN", "PHONE", "EMAIL", "ADDRESS", "HOSPITAL",
                "ID_NUMBER", "URL", "DATE"}


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus(path: str) -> Dict[str, Dict[str, Any]]:
    return {row["doc_id"]: row for row in load_jsonl(path)}


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and a[1] > b[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="AMO-DeID 运行结果逐实体审阅")
    parser.add_argument("--run", required=True)
    parser.add_argument("--corpus", default="data/pre/pre_corpus.jsonl")
    parser.add_argument("--method", default="amo_deid")
    parser.add_argument("--tier", default="L2")
    args = parser.parse_args()

    docs = load_corpus(args.corpus)
    records = load_jsonl(os.path.join(args.run, "records.jsonl"))
    frozen = {row["doc_id"]: row["detections"] for row in load_jsonl(
        os.path.join(args.run, "frozen_detections.jsonl"))}

    # 1) 公平性：同一文档在各方法下必须使用相同的检测指纹
    hashes: Dict[str, Dict[str, str]] = defaultdict(dict)
    for record in records:
        hashes[record["doc_id"]][record["method"]] = record["metrics"].get(
            "detections_hash", "")
    mismatched = {
        doc_id: mapping for doc_id, mapping in hashes.items()
        if len(set(mapping.values())) > 1}
    frozen_mismatch = []
    from amo_deid.detector import Detection
    from amo_deid.pipeline import detections_hash
    for doc_id, mapping in hashes.items():
        expected_hash = detections_hash(
            [Detection.from_dict(item) for item in frozen.get(doc_id, [])])
        if any(value != expected_hash for value in mapping.values()):
            frozen_mismatch.append(doc_id)

    # 2) 逐实体动作表
    rows: List[Dict[str, Any]] = []
    unsafe: List[Dict[str, Any]] = []
    quasi_rows: List[Dict[str, Any]] = []
    stop_reasons: Counter = Counter()
    from amo_deid.config import PolicyConfig
    from amo_deid.schema import Tier as _Tier
    policy_config = PolicyConfig()
    tier = _Tier.parse(args.tier)
    for record in records:
        if record["method"] != args.method:
            continue
        doc = docs.get(record["doc_id"], {})
        detections = frozen.get(record["doc_id"], [])
        detected_spans = [(d["start"], d["end"]) for d in detections]
        suggestions = []
        for rnd in record["rounds"]:
            stop_reasons[(rnd["round_index"], rnd["stop_reason"])] += 1
            for item in rnd.get("audit_suggestions", []):
                suggestions.append(item)
        blocked = [b for rnd in record["rounds"]
                   for b in rnd["blocked_actions"]]
        actions = {a["entity_id"]: a for a in record["action_log"]}

        text_out = record.get("text_out", "")
        for gold in doc.get("phi", []):
            span = (gold["start"], gold["end"])
            detected = any(overlaps(span, other) for other in detected_spans)
            applied = [a for a in actions.values()
                       if a["original_text"] == gold["text"]]
            residual = gold["text"].lower() in text_out.lower() if text_out else None
            row = {
                "doc_id": record["doc_id"],
                "entity_id": ",".join(a["entity_id"] for a in applied) or "-",
                "type": gold["type"],
                "surface": gold["text"],
                "detected": detected,
                "risk": "direct" if gold["type"] in DIRECT_TYPES else "quasi",
                "applied_actions": ",".join(
                    a["action"] for a in applied) or "-",
                "audit_suggestions_n": len(suggestions),
                "blocked_n": len(blocked),
                "final_residual": residual,
                "stop_reason": record["metrics"].get("stop_reason", ""),
                "status": record["status"],
            }
            rows.append(row)
            if detected and gold["type"] in DIRECT_TYPES and residual:
                unsafe.append({
                    "doc_id": record["doc_id"], "type": gold["type"],
                    "surface": gold["text"],
                    "applied": row["applied_actions"],
                    "stop_reason": row["stop_reason"]})
            if gold["type"] in {"AGE", "GEOGRAPHIC_LOCATION", "ZIP",
                                "OCCUPATION"}:
                quasi_rows.append({
                    "doc_id": record["doc_id"],
                    "type": gold["type"],
                    "surface": gold["text"],
                    "in_scope": policy_config.in_tier_scope(
                        gold["type"], tier),
                    "detected": detected,
                    "applied": row["applied_actions"],
                    "residual": residual,
                    "stop_reason": row["stop_reason"]})

    csv_path = os.path.join(args.run, "analysis_{}.csv".format(args.method))
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# 逐实体审阅：{}".format(args.method), ""]
    lines.append("## 检测输入公平性")
    lines.append("")
    lines.append("- 文档数：{}".format(len(hashes)))
    lines.append("- 文档内各方法检测哈希不一致：{}".format(
        list(mismatched.keys()) or "无"))
    lines.append("- 与 frozen_detections.jsonl 不一致：{}".format(
        frozen_mismatch or "无"))
    lines.append("")
    lines.append("## 轮次停止原因")
    lines.append("")
    for (round_index, reason), count in sorted(stop_reasons.items()):
        lines.append("- round {} / {}: {}".format(round_index, reason, count))
    lines.append("")
    lines.append("## 准标识符残留分解")
    lines.append("")
    buckets: Dict[Tuple[str, bool, str], Dict[str, int]] = defaultdict(
        lambda: {"n": 0, "residual": 0})
    for item in quasi_rows:
        key = (item["type"], bool(item["in_scope"]), item["applied"])
        buckets[key]["n"] += 1
        buckets[key]["residual"] += 1 if item["residual"] else 0
    lines.append("| type | 在档位范围内 | 最终动作 | 总数 | 残留 |")
    lines.append("|---|---|---|---|---|")
    for (entity_type, in_scope, applied), value in sorted(buckets.items()):
        lines.append("| {} | {} | {} | {} | {} |".format(
            entity_type, "是" if in_scope else "否", applied,
            value["n"], value["residual"]))
    lines.append("")
    lines.append("## 已检测直接标识符的不安全终态（{} 条）".format(len(unsafe)))
    lines.append("")
    if unsafe:
        for item in unsafe:
            lines.append("- `{}` {} `{}` applied={} stop={}".format(
                item["doc_id"], item["type"], item["surface"],
                item["applied"], item["stop_reason"]))
    else:
        lines.append("- 无")
    lines.append("")
    md_path = os.path.join(args.run, "analysis_{}.md".format(args.method))
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print("\n".join(lines))
    print("CSV: {}".format(csv_path))


if __name__ == "__main__":
    main()
