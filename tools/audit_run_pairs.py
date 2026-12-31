"""对任意 run 做配对统计 + 候选质量审计（只读，不修改 run 内文件）。

输出：
- 方法间逐文档配对转移（改善/变差/始终泄露/始终不泄露）
- vp 聚类或文档级配对 Bootstrap（5000 次、seed=7）与 Holm 校正
- accepted new_span 质量：TP / 类型不一致 / 边界扩展 / 自指 / 非 PHI
- 困难负样本逐文档变化；成本与调用
用法：
    python tools\\audit_run_pairs.py --run runs/<dir> --corpus data/pre/pre_corpus_v3.jsonl --split dev
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_corpus(path, split):
    corpus = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                doc = json.loads(line)
                if doc.get("split") == split:
                    corpus[doc["doc_id"]] = doc
    return corpus


def load_frozen(run):
    frozen = {}
    path = os.path.join(run, "frozen_detections.jsonl")
    if not os.path.exists(path):
        return frozen
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                frozen[item["doc_id"]] = item["detections"]
    return frozen


def overlaps(a, b):
    return a[0] < b[1] and a[1] > b[0]


def cluster_bootstrap(diff, clusters, reps=5000, seed=7):
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for doc_id, value in diff.items():
        groups[clusters[doc_id]].append(value)
    keys = list(groups)
    stats = []
    for _ in range(reps):
        sample = []
        for _ in range(len(keys)):
            sample.extend(groups[rng.choice(keys)])
        stats.append(sum(sample) / len(sample))
    stats.sort()
    return (sum(diff.values()) / len(diff), stats[int(0.025 * reps)],
            stats[int(0.975 * reps) - 1], len(keys))


def holm(pvals):
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted = {}
    running = 0.0
    for index, (name, p) in enumerate(ordered):
        value = min(1.0, p * (m - index))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--corpus", default="data/pre/pre_corpus_v3.jsonl")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--baselines", default="fixed_typed_mask")
    parser.add_argument("--cluster", default="vp_id",
                        choices=["vp_id", "stratum", "doc"])
    args = parser.parse_args()

    corpus = load_corpus(args.corpus, args.split)
    frozen = load_frozen(args.run)
    records = []
    with open(os.path.join(args.run, "records.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    by = {(r["doc_id"], r["method"]): r for r in records}
    methods = sorted({r["method"] for r in records})
    summary = json.load(open(os.path.join(args.run, "summary.json"),
                             encoding="utf-8"))

    # 1. 配对转移
    baselines = [m.strip() for m in args.baselines.split(",") if m.strip()]
    transitions = {}
    for base in baselines:
        if (next(iter(corpus)), base) not in by:
            continue
        cells = collections.Counter()
        for doc_id in corpus:
            if (doc_id, base) not in by or (doc_id, "amo_deid") not in by:
                continue
            cells[(by[(doc_id, base)]["metrics"]["doc_hard_leak"],
                   by[(doc_id, "amo_deid")]["metrics"]["doc_hard_leak"])] += 1
        transitions[base] = {
            "improved": cells[(1.0, 0.0)], "worsened": cells[(0.0, 1.0)],
            "both_leak": cells[(1.0, 1.0)], "both_clean": cells[(0.0, 0.0)]}

    # 2. Bootstrap
    clusters = (
        {d: d for d in corpus} if args.cluster == "doc"
        else {d: doc.get("vp_id", doc.get("stratum", d))
              for d, doc in corpus.items()})
    boot = {}
    for base in baselines + (["amo_deid_no_safety_net"]
                             if "amo_deid_no_safety_net" in methods else []):
        if (next(iter(corpus)), base) not in by:
            continue
        for key in ("doc_hard_leak", "direct_residual_rate",
                    "quasi_residual_rate"):
            diff = {d: by[(d, "amo_deid")]["metrics"][key]
                    - by[(d, base)]["metrics"][key]
                    for d in corpus
                    if (d, base) in by and (d, "amo_deid") in by}
            mean, lo, hi, n_clusters = cluster_bootstrap(diff, clusters)
            boot["{}|{}".format(base, key)] = {
                "mean": round(mean, 4), "ci_low": round(lo, 4),
                "ci_high": round(hi, 4), "clusters": n_clusters}
    pvals = {}
    for base in baselines:
        entry = boot.get("{}|doc_hard_leak".format(base))
        if not entry:
            continue
        se = (entry["ci_high"] - entry["ci_low"]) / (2 * 1.96)
        z = abs(entry["mean"]) / se if se > 0 else 0.0
        pvals[base] = 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
    adjusted = holm(pvals) if pvals else {}

    # 3. 候选质量
    cand_rows = []
    for doc_id in sorted(corpus):
        record = by.get((doc_id, "amo_deid"))
        if not record:
            continue
        doc = corpus[doc_id]
        gold = doc["phi"]
        seen = set()
        for rd in record["rounds"]:
            for item in rd.get("new_span_log", []):
                if item["status"] != "accepted":
                    continue
                # 同一文本片段的不同出现位置/轮次是独立候选，不能按 (text,type) 合并
                key = (rd.get("round_index"), item.get("start"), item.get("end"),
                       item["text"], item["type"])
                if key in seen:
                    continue
                seen.add(key)
                same = [g for g in gold if g["text"] == item["text"]]
                if any(g["type"] == item["type"] for g in same):
                    verdict, gold_types = "exact_typed", item["type"]
                elif same:
                    verdict = "exact_type_mismatch"
                    gold_types = ",".join(sorted({g["type"] for g in same}))
                elif item["text"] in record["text_in"]:
                    overlapped = [g for g in gold
                                  if g["text"] in item["text"]
                                  and overlaps((g["start"], g["end"]),
                                               (item["start"], item["end"]))]
                    verdict = ("boundary_extend" if overlapped
                               else "nonphi_false_new")
                    gold_types = ",".join(sorted({g["type"] for g in overlapped}))
                else:
                    verdict, gold_types = "derived_text_false_new", ""
                covered_fn = any(
                    not any(overlaps((g["start"], g["end"]),
                                     (x["start"], x["end"]))
                            for x in frozen.get(doc_id, []))
                    for g in same)
                cand_rows.append({
                    "doc_id": doc_id, "type": item["type"],
                    "text": item["text"], "verdict": verdict,
                    "gold_types": gold_types,
                    "covers_initial_fn": covered_fn,
                    "occurrences": record["text_in"].count(item["text"])})
    cand_counts = dict(collections.Counter(r["verdict"] for r in cand_rows))

    # 4. 困难负样本
    hn = []
    for doc_id, doc in corpus.items():
        negs = doc.get("hard_negatives", [])
        if not negs:
            continue
        record = by.get((doc_id, "amo_deid"))
        if not record:
            continue
        altered = [h for h in negs if h["text"] not in record["text_out"]]
        if altered:
            hn.append({"doc_id": doc_id,
                       "stratum": doc.get("stratum"),
                       "altered": len(altered), "total": len(negs),
                       "fragments": [h["text"][:80] for h in altered]})

    # Holm 校正：保留原始浮点数，并提供可报告的字符串（避免舍入成 0.0）
    p_display = {}
    for base, value in adjusted.items():
        if value == 0.0 or value < 1e-16:
            p_display[base] = "p < 1e-16（低于双精度可报告下限，正态近似）"
        else:
            p_display[base] = "p = %.3e（Holm 校正，正态近似）" % value

    # 5. C/D 安全网分析：仅保留共享审计轨迹逐轮一致的文档
    safety_net = {"available": False}
    if ("amo_deid_no_safety_net" in methods
            and "amo_deid" in methods):
        consistent, excluded = [], []
        for doc_id in corpus:
            left = by.get((doc_id, "amo_deid_no_safety_net"))
            right = by.get((doc_id, "amo_deid"))
            if not left or not right:
                continue
            left_hashes = [rd.get("audit_trace_hash") for rd in left["rounds"]]
            right_hashes = [rd.get("audit_trace_hash") for rd in right["rounds"]]
            same = (left_hashes == right_hashes
                    and all(bool(h) for h in left_hashes)
                    and len(left_hashes) == len(right_hashes))
            if same:
                consistent.append(doc_id)
            else:
                excluded.append({
                    "doc_id": doc_id,
                    "left_trace": left_hashes, "right_trace": right_hashes,
                    "left_stop": [rd.get("stop_reason") for rd in left["rounds"]],
                    "left_errors": [e for rd in left["rounds"]
                                    for e in rd.get("errors", [])][:3],
                    "left_unsafe_detected_direct":
                        left["metrics"].get("unsafe_detected_direct"),
                    "right_unsafe_detected_direct":
                        right["metrics"].get("unsafe_detected_direct")})
        def mean_metric(method, docs, key):
            return round(sum(by[(d, method)]["metrics"][key] for d in docs)
                         / len(docs), 4) if docs else None
        def total_metric(method, docs, key):
            return sum(by[(d, method)]["metrics"].get(key, 0)
                       for d in docs)
        safety_net = {
            "available": True,
            "consistent_docs": len(consistent),
            "excluded_docs": excluded,
            "by_method": {
                method: {
                    "doc_hard_leak": mean_metric(method, consistent,
                                                 "doc_hard_leak"),
                    "direct_residual_rate": mean_metric(
                        method, consistent, "direct_residual_rate"),
                    "quasi_residual_rate": mean_metric(
                        method, consistent, "quasi_residual_rate"),
                    "unsafe_detected_direct": total_metric(
                        method, consistent, "unsafe_detected_direct"),
                    "new_span_accepted": total_metric(
                        method, consistent, "new_span_accepted"),
                    "fp_corrections": total_metric(
                        method, consistent, "fp_corrections"),
                    "llm_calls": sum(by[(d, method)].get("llm_calls", 0)
                                     for d in consistent),
                } for method in ("amo_deid_no_safety_net", "amo_deid")},
            "paired_diff_right_minus_left": {
                "doc_hard_leak": round(sum(
                    by[(d, "amo_deid")]["metrics"]["doc_hard_leak"]
                    - by[(d, "amo_deid_no_safety_net")]["metrics"]["doc_hard_leak"]
                    for d in consistent) / len(consistent), 4) if consistent else None,
                "direct_residual_rate": round(sum(
                    by[(d, "amo_deid")]["metrics"]["direct_residual_rate"]
                    - by[(d, "amo_deid_no_safety_net")]["metrics"]["direct_residual_rate"]
                    for d in consistent) / len(consistent), 4) if consistent else None,
                "quasi_residual_rate": round(sum(
                    by[(d, "amo_deid")]["metrics"]["quasi_residual_rate"]
                    - by[(d, "amo_deid_no_safety_net")]["metrics"]["quasi_residual_rate"]
                    for d in consistent) / len(consistent), 4) if consistent else None,
                "unsafe_detected_direct": total_metric(
                    "amo_deid", consistent, "unsafe_detected_direct")
                - total_metric("amo_deid_no_safety_net", consistent,
                               "unsafe_detected_direct")}}

    result = {
        "run": args.run,
        "split": args.split,
        "methods": methods,
        "cost": summary.get("cost"),
        "transitions": transitions,
        "bootstrap": boot,
        "holm_raw_p": {k: v for k, v in adjusted.items()},
        "holm_doc_hard_leak": p_display,
        "candidate_counts": cand_counts,
        "hard_negative_docs": hn,
        "safety_net": safety_net,
    }
    out_dir = os.path.join("analysis", "paired",
                           os.path.basename(args.run.rstrip("/\\")))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "paired.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "candidates.csv"), "w", newline="",
              encoding="utf-8-sig") as handle:
        if cand_rows:
            writer = csv.DictWriter(handle, fieldnames=list(cand_rows[0].keys()))
            writer.writeheader()
            writer.writerows(cand_rows)
    print(json.dumps({k: result[k] for k in (
        "cost", "transitions", "bootstrap", "holm_doc_hard_leak",
        "candidate_counts")}, ensure_ascii=False, indent=2))
    print("hard_negative_docs", len(hn), "written", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
