"""真实临床 IE 效用评价：对原文与各方法脱敏文本抽取临床实体并与金标准比较。

金标准只用于评价，不输入任何脱敏方法；评价器与脱敏器完全解耦。

坐标处理：金标准术语坐标属于原文，脱敏后文本长度会变化。评价器先用
difflib.SequenceMatcher 做词级对齐，再把内容完全相同的词逐字符映射；
只有每个字符都被映射且映射后连续的术语才获得输出坐标，跨越替换区间或表面
已被替换的术语计为丢失（仍保留在召回分母）。预测坐标本身就是输出文本坐标，
不做任何“先映射预测再比较”的处理。

两种匹配口径（均要求类别一致）：
- strict ：预测片段与映射后的金标准术语 start/end 完全一致；
- lenient：预测片段覆盖映射后的金标准术语 >=50% 字符（敏感性分析，不替代 strict）。

做法：
    .venv_ner\\Scripts\\python tools\\evaluate_utility.py --run runs/<dir> --split dev
"""
from __future__ import annotations

import argparse
import collections
import csv
import difflib
import json
import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid.ner_adapters import ClinicalIEExtractor  # noqa: E402

CATEGORY = {"condition": "CONDITION", "medication": "MEDICATION", "lab": "LAB"}
TOKEN_PATTERN = re.compile(r"\S+\s*")


def gold_terms(doc):
    terms = []
    for term in doc.get("clinical_terms", []):
        category = CATEGORY.get(term.get("category"))
        if category:
            terms.append((term["start"], term["end"], category,
                          term["term"]))
    return terms


def tokenize(text):
    return [(m.start(), m.end(), m.group(0))
            for m in TOKEN_PATTERN.finditer(text)]


def alignment_char_map(text_in, text_out):
    """按词级对齐建立原文到输出的字符映射 {原字符下标: 输出字符下标}。

    只有内容完全相同的词（含其后的空白）才逐字符映射；被替换区间不产生映射，
    因此替换文本（如 "[NAME]" 或 "[aspirin]"）不会被误当成原文内容。
    """
    left = tokenize(text_in)
    right = tokenize(text_out)
    matcher = difflib.SequenceMatcher(
        a=[t[2] for t in left], b=[t[2] for t in right], autojunk=False)
    mapping = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            src_start, src_end, src_text = left[block.a + k]
            dst_start, dst_end, dst_text = right[block.b + k]
            if src_text != dst_text or (src_end - src_start) != (dst_end - dst_start):
                continue
            for offset in range(src_end - src_start):
                mapping[src_start + offset] = dst_start + offset
    return mapping


def map_gold_to_output(doc, text_out):
    """把原文金标准术语映射到输出文本坐标，返回 (mapped, total)。

    用词级对齐逐字符映射：术语范围内每个字符都必须有映射且映射后连续，
    起点映射到终点必须落在文本内。跨越替换区间、或表面已被替换的术语视为丢失
    （不映射，但仍计入 total 召回分母）。重复出现的同名术语按其各自原始偏移
    分别映射，不依赖“第一个/最近出现位置”。
    """
    text_in = doc["text"]
    mapping = alignment_char_map(text_in, text_out)
    mapped = []
    total = 0
    for term in doc.get("clinical_terms", []):
        category = CATEGORY.get(term.get("category"))
        if not category:
            continue
        total += 1
        start, end = int(term["start"]), int(term["end"])
        if start >= end:
            continue
        positions = [mapping.get(index) for index in range(start, end)]
        if any(pos is None for pos in positions):
            continue
        contiguous = all(positions[i] == positions[i - 1] + 1
                         for i in range(1, len(positions)))
        if not contiguous or positions[-1] + 1 > len(text_out):
            continue
        mapped.append((positions[0], positions[-1] + 1, category))
    return mapped, total


def overlap_len(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _prf(tp, n_pred, n_gold):
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score_strict(predicted, gold, total_gold=None):
    """start/end 与类型完全一致才计命中。"""
    total = total_gold if total_gold is not None else len(gold)
    tp = len(set(predicted) & set(gold))
    return _prf(tp, len(set(predicted)), total)


def score_lenient(predicted, gold, total_gold=None, coverage=0.5):
    """预测片段覆盖金标准术语 >= coverage 字符且类别一致计命中（敏感性）。"""
    total = total_gold if total_gold is not None else len(gold)
    used_pred = set()
    tp = 0
    for gs, ge, gc in gold:
        span = max(1, ge - gs)
        for pi, (ps, pe, pc) in enumerate(predicted):
            if pi in used_pred or pc != gc:
                continue
            if overlap_len((gs, ge), (ps, pe)) >= coverage * span:
                used_pred.add(pi)
                tp += 1
                break
    return _prf(tp, len(predicted), total)


def evaluate_text(extractor, doc, text_out):
    predicted = [(p["start"], p["end"], p["type"])
                 for p in extractor.extract(text_out)]
    mapped, total = map_gold_to_output(doc, text_out)
    strict = score_strict(predicted, mapped, total)
    lenient = score_lenient(predicted, mapped, total)
    preserved = len(mapped) / total if total else 0.0
    return strict, lenient, preserved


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--corpus", default="data/pre/pre_corpus_v3.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--ie-model", default="models/ie_finetune_pre_v1")
    parser.add_argument("--min-score", type=float, default=0.30)
    parser.add_argument("--ie-decoding", default="loose",
                        choices=["loose", "strict"],
                        help="loose: 任意非 O 标签按类型聚合（孤立 I-/L- 视为起点）；strict: 严格 BIOUL")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    corpus = {}
    with open(args.corpus, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                doc = json.loads(line)
                if doc.get("split") == args.split:
                    corpus[doc["doc_id"]] = doc
    records = []
    with open(os.path.join(args.run, "records.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))

    extractor = ClinicalIEExtractor(args.ie_model, min_score=args.min_score,
                                    decoding=args.ie_decoding)
    methods = sorted({r["method"] for r in records})

    def aggregate(pairs):
        strict_rows = [x[0] for x in pairs]
        lenient_rows = [x[1] for x in pairs]
        preserved = [x[2] for x in pairs]
        return (
            statistics.mean(x[0] for x in strict_rows),
            statistics.mean(x[1] for x in strict_rows),
            statistics.mean(x[2] for x in strict_rows),
            statistics.mean(x[0] for x in lenient_rows),
            statistics.mean(x[1] for x in lenient_rows),
            statistics.mean(x[2] for x in lenient_rows),
            statistics.mean(preserved),
        )

    raw_pairs = [evaluate_text(extractor, doc, doc["text"])
                 for doc in corpus.values()]
    raw = aggregate(raw_pairs)
    per_doc = {"raw_undeidentified": {
        doc_id: evaluate_text(extractor, doc, doc["text"])
        for doc_id, doc in corpus.items()}}

    rows = [{
        "method": "raw_undeidentified",
        "strict_precision": round(raw[0], 4), "strict_recall": round(raw[1], 4),
        "strict_f1": round(raw[2], 4), "strict_f1_delta_vs_raw": 0.0,
        "lenient_precision": round(raw[3], 4), "lenient_recall": round(raw[4], 4),
        "lenient_f1": round(raw[5], 4), "lenient_f1_delta_vs_raw": 0.0,
        "term_preservation": round(raw[6], 4),
        "docs": len(corpus),
    }]
    for method in methods:
        pairs = []
        per_doc[method] = {}
        for record in records:
            if record["method"] != method:
                continue
            doc = corpus.get(record["doc_id"])
            if doc is None:
                continue
            result = evaluate_text(extractor, doc, record["text_out"])
            pairs.append(result)
            per_doc[method][record["doc_id"]] = result
        stats = aggregate(pairs)
        rows.append({
            "method": method,
            "strict_precision": round(stats[0], 4),
            "strict_recall": round(stats[1], 4),
            "strict_f1": round(stats[2], 4),
            "strict_f1_delta_vs_raw": round(stats[2] - raw[2], 4),
            "lenient_precision": round(stats[3], 4),
            "lenient_recall": round(stats[4], 4),
            "lenient_f1": round(stats[5], 4),
            "lenient_f1_delta_vs_raw": round(stats[5] - raw[5], 4),
            "term_preservation": round(stats[6], 4),
            "docs": len(pairs),
        })

    # 逐文档配对差 + 聚类 Bootstrap（聚类单位 = vp_id，缺失时退化为文档）
    clusters = {doc_id: doc.get("vp_id", doc_id)
                for doc_id, doc in corpus.items()}
    paired = {}
    for method in methods:
        if method not in per_doc:
            continue
        for reference in ("raw_undeidentified", "fixed_typed_mask"):
            if reference not in per_doc:
                continue
            shared = sorted(set(per_doc[method]) & set(per_doc[reference]))
            if not shared:
                continue
            for index, label in ((0, "strict_f1"), (1, "lenient_f1")):
                diff = {doc_id: per_doc[method][doc_id][index][2]
                        - per_doc[reference][doc_id][index][2]
                        for doc_id in shared}
                mean, low, high, n_clusters = cluster_bootstrap(diff, clusters)
                key = "{}|{}|{}".format(method, reference, label)
                paired[key] = {
                    "mean_delta": round(mean, 4),
                    "ci_low": round(low, 4), "ci_high": round(high, 4),
                    "clusters": n_clusters, "docs": len(shared),
                    "improved": sum(1 for v in diff.values() if v > 1e-9),
                    "worsened": sum(1 for v in diff.values() if v < -1e-9),
                    "tied": sum(1 for v in diff.values() if abs(v) <= 1e-9)}

    header = ("%-26s strict(P %.3f R %.3f F1 %.3f dF1 %+.3f)  "
              "lenient(P %.3f R %.3f F1 %.3f dF1 %+.3f)  preserve %.3f  n=%d")
    for row in rows:
        print(header % (row["method"], row["strict_precision"],
                        row["strict_recall"], row["strict_f1"],
                        row["strict_f1_delta_vs_raw"],
                        row["lenient_precision"], row["lenient_recall"],
                        row["lenient_f1"], row["lenient_f1_delta_vs_raw"],
                        row["term_preservation"], row["docs"]))
    for key in sorted(paired):
        entry = paired[key]
        print("PAIRED %-58s d=%+.4f CI[%+.4f,%+.4f] cl=%d imp=%d wor=%d tied=%d"
              % (key, entry["mean_delta"], entry["ci_low"], entry["ci_high"],
                 entry["clusters"], entry["improved"], entry["worsened"],
                 entry["tied"]))

    out_dir = args.out or os.path.join("analysis", "utility",
                                       os.path.basename(args.run.rstrip("/\\")))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "utility.csv"), "w", newline="",
              encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(out_dir, "utility_paired.json"), "w",
              encoding="utf-8") as handle:
        json.dump(paired, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "utility.json"), "w", encoding="utf-8") as handle:
        json.dump({"run": args.run, "split": args.split,
                   "ie_model": args.ie_model,
                   "match_definitions": {
                       "strict": "预测片段与映射后的金标准 start/end 完全一致且类别一致",
                       "lenient": "预测片段覆盖映射后金标准 >=50% 字符且类别一致（敏感性分析）",
                       "term_preservation": "金标准术语经 difflib 对齐后仍完整落在未改动匹配块内的比例"},
                   "rows": rows, "paired": paired}, handle,
                  ensure_ascii=False, indent=2)
    print("written", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
