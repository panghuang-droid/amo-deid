"""Occurrence-aware summary of provenance-mapped accepted candidates.

Read-only aggregation over the JSONL files produced by replay_provenance.py.
Writes summary JSON to analysis/occurrence_aware_eval/. Contains counts and
document IDs; no source text is emitted.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "occurrence_aware_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amo_deid.asq_loader import load_asq

RUN_TEST = ROOT / "runs/20261230T185606_test100_realner_frozen_api"
RUN_DEV = ROOT / "runs/20261230T183253_dev100_realner_api"
RUN_ASQ = ROOT / "runs/20261230T164015_asq1051_v1_api"
TAB_FINAL = (ROOT / "runs/20261230T212454_tab_full1268_config023_v2b_api"
             / "resume_20261230T221449/final/record_summaries.jsonl")


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def overlaps(a, b):
    return a[0] < b[1] and a[1] > b[0]


def load_pre_docs():
    docs = {}
    for d in load_jsonl(ROOT / "data/pre/pre_corpus_v3.jsonl"):
        docs[d["doc_id"]] = d
    return docs


def load_asq_docs():
    return {d["doc_id"]: d for d in load_asq(str(ROOT / "asq_phi.jsonl"))}


def frozen_for(run_dir):
    return {r["doc_id"]: r["detections"]
            for r in load_jsonl(run_dir / "frozen_detections.jsonl")}


def old_surface_credited_occurrences(csv_path, corpus_docs, frozen):
    """Count unique missed gold occurrences whose surface matches an old
    covered candidate (the occurrence-blind old definition)."""
    import csv
    by_doc = collections.defaultdict(set)
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("covers_initial_fn")).lower() != "true":
                continue
            doc_id = row.get("doc_id") or row.get("doc")
            by_doc[doc_id].add(row["text"])
    total = 0
    for doc_id, texts in by_doc.items():
        gold = corpus_docs.get(doc_id, {}).get("phi", [])
        det = frozen.get(doc_id, [])
        for g in gold:
            if g["text"] not in texts:
                continue
            if not any(overlaps((g["start"], g["end"]), (x["start"], x["end"]))
                       for x in det):
                total += 1
    return total


def summarize_amo(name, cand_path, corpus_docs, frozen, old_csv):
    rows = load_jsonl(cand_path)
    old_counts = collections.Counter(r["old_verdict"] for r in rows)
    new_counts = collections.Counter(r["new_verdict"] for r in rows)
    transitions = collections.Counter(
        (r["old_verdict"], r["new_verdict"]) for r in rows)
    changed_docs = sorted({r["doc_id"] for r in rows
                           if r["old_verdict"] != r["new_verdict"]})
    # coverage
    old_cov_cands = [r for r in rows if r["old_covers_initial_fn"]]
    new_cov_cands = [r for r in rows if r["new_covers_initial_fn"]]
    new_exact_unique = collections.defaultdict(set)
    new_contains_unique = collections.defaultdict(set)
    for r in rows:
        for a, b in r.get("new_exact_gold_occ", []):
            new_exact_unique[r["doc_id"]].add((a, b))
        for a, b in r.get("new_contains_gold_occ", []):
            new_contains_unique[r["doc_id"]].add((a, b))
    # initial missed gold occurrences and unique recovered occurrences
    missed_total = 0          # no overlapping frozen detection
    exact_missed_total = 0    # no frozen detection with identical span and type
    missed_docs = 0
    for doc_id, doc in corpus_docs.items():
        gold = doc.get("phi", [])
        det = frozen.get(doc_id, [])
        hit = False
        for g in gold:
            if not any(x["start"] == g["start"] and x["end"] == g["end"]
                       and x["type"] == g["type"] for x in det):
                exact_missed_total += 1
            if not any(overlaps((g["start"], g["end"]), (x["start"], x["end"]))
                       for x in det):
                missed_total += 1
                hit = True
        if hit:
            missed_docs += 1
    uniq_exact = sum(len(v) for v in new_exact_unique.values())
    uniq_contains = sum(len(v) for v in new_contains_unique.values())
    typed_occ = collections.defaultdict(set)
    mismatch_occ = collections.defaultdict(set)
    for r in rows:
        if r["new_verdict"] == "exact_typed":
            for a, b in r.get("new_exact_gold_occ", []):
                typed_occ[r["doc_id"]].add((a, b))
        elif r["new_verdict"] == "exact_type_mismatch":
            for a, b in r.get("new_exact_gold_occ", []):
                mismatch_occ[r["doc_id"]].add((a, b))
    uniq_typed = sum(len(v) for v in typed_occ.values())
    uniq_mismatch = sum(len(v) for v in mismatch_occ.values())
    # repeated-surface candidates
    repeat_rows = [r for r in rows if r.get("surface_occurrences_in_orig", 0) > 1]
    hn_rows = [r for r in rows if r.get("hard_negative_doc")]
    res = {
        "dataset": name,
        "n_candidates": len(rows),
        "mapped": sum(1 for r in rows if r["mapped"]),
        "unmapped": sum(1 for r in rows if not r["mapped"]),
        "unmapped_text_present_in_orig": sum(
            1 for r in rows if not r["mapped"]
            and r.get("surface_occurrences_in_orig", 0) > 0),
        "unmapped_derived_text": sum(
            1 for r in rows if not r["mapped"]
            and r.get("surface_occurrences_in_orig", 0) == 0),
        "old_verdict_counts": dict(sorted(old_counts.items())),
        "new_verdict_counts": dict(sorted(new_counts.items())),
        "transition_counts": {
            "%s->%s" % k: v for k, v in sorted(transitions.items())},
        "label_changed_candidates": sum(
            1 for r in rows if r["old_verdict"] != r["new_verdict"]),
        "label_changed_docs_count": len(changed_docs),
        "label_changed_docs": changed_docs,
        "covered_fn": {
            "old_candidate_count": len(old_cov_cands),
            "old_surface_credited_unique_gold_occurrences":
                old_surface_credited_occurrences(old_csv, corpus_docs, frozen),
            "new_candidate_count": len(new_cov_cands),
            "new_unique_exact_gold_occurrences": uniq_exact,
            "new_unique_exact_typed_gold_occurrences": uniq_typed,
            "new_unique_type_mismatch_gold_occurrences": uniq_mismatch,
            "new_unique_contains_gold_occurrences": uniq_contains,
            "initial_missed_gold_occurrences_no_overlap_total": missed_total,
            "initial_missed_gold_occurrences_no_exact_span_type_total":
                exact_missed_total,
            "initial_missed_docs_total": missed_docs,
            "new_unique_typed_occurrence_rate_no_overlap": (
                round(uniq_typed / missed_total, 4) if missed_total else None),
            "new_unique_typed_occurrence_rate_no_exact_span_type": (
                round(uniq_typed / exact_missed_total, 4)
                if exact_missed_total else None),
            "new_unique_exact_occurrence_rate_no_overlap": (
                round(uniq_exact / missed_total, 4) if missed_total else None),
            "new_unique_exact_occurrence_rate_no_exact_span_type": (
                round(uniq_exact / exact_missed_total, 4)
                if exact_missed_total else None),
        },
        "repeated_surface_candidates": len(repeat_rows),
        "repeated_surface_breakdown": {
            "%s->%s" % k: v for k, v in sorted(collections.Counter(
                (r["old_verdict"], r["new_verdict"]) for r in repeat_rows).items())},
        "hard_negative_docs_candidates": {
            "candidates": len(hn_rows),
            "docs": len({r["doc_id"] for r in hn_rows}),
            "old": dict(sorted(collections.Counter(
                r["old_verdict"] for r in hn_rows).items())),
            "new": dict(sorted(collections.Counter(
                r["new_verdict"] for r in hn_rows).items())),
        },
    }
    return res, rows


def summarize_tab(cand_path, split_map):
    rows = load_jsonl(cand_path)
    def block(sub):
        return {
            "candidates": len(sub),
            "old": dict(sorted(collections.Counter(
                r["tab_old_label"] for r in sub).items())),
            "occurrence_aligned": dict(sorted(collections.Counter(
                r["tab_occ_label"] for r in sub).items())),
            "transitions": {
                "%s->%s" % k: v for k, v in sorted(collections.Counter(
                    (r["tab_old_label"], r["tab_occ_label"])
                    for r in sub).items())},
            "label_changed_docs_count": len({
                r["doc_id"] for r in sub
                if r["tab_old_label"] != r["tab_occ_label"]}),
            "label_changed_docs": sorted({
                r["doc_id"] for r in sub
                if r["tab_old_label"] != r["tab_occ_label"]}),
        }
    out = {"dataset": "tab_full1268_v2b", "overall": block(rows),
           "by_split": {}}
    for sp in sorted(set(split_map.values())):
        sub = [r for r in rows if split_map.get(r["doc_id"]) == sp]
        out["by_split"][sp] = block(sub)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pre = load_pre_docs()
    test_docs = {k: v for k, v in pre.items() if v.get("split") == "test"}
    dev_docs = {k: v for k, v in pre.items() if v.get("split") == "dev"}
    asq_docs = load_asq_docs()
    summary = {}
    for name, path, docs, run, old_csv in [
        ("self_built_test100_realner_frozen",
         OUT / "candidates_self_built_test100_realner_frozen.jsonl",
         test_docs, RUN_TEST,
         ROOT / "analysis/paired/20261230T185606_test100_realner_frozen_api/candidates.csv"),
        ("self_built_dev100_realner",
         OUT / "candidates_self_built_dev100_realner.jsonl",
         dev_docs, RUN_DEV,
         ROOT / "analysis/paired/20261230T183253_dev100_realner_api/candidates.csv"),
        ("asq1051_v1", OUT / "candidates_asq1051_v1.jsonl",
         asq_docs, RUN_ASQ,
         ROOT / "analysis/asq1051/candidates.csv"),
    ]:
        res, _ = summarize_amo(name, path, docs, frozen_for(run), old_csv)
        summary[name] = res
    split_map = {}
    for r in load_jsonl(TAB_FINAL):
        if r.get("method") == "amo_deid":
            split_map[r["doc_id"]] = r.get("split", "test")
    summary["tab_full1268_v2b"] = summarize_tab(
        OUT / "candidates_tab_full1268_v2b.jsonl", split_map)
    (OUT / "occurrence_aware_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:8000])


if __name__ == "__main__":
    main()
