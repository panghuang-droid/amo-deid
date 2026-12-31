"""Re-run TAB paired cluster bootstrap at B=5000 without API calls.

Reads frozen final outputs only; keeps original B=1000 file untouched.
Writes paper/tab_bootstrap_b5000.json and stability comparison artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools import run_tab_full_api as rfa  # noqa: E402

SPLITS = ["train", "dev", "dev_engineering", "dev_other", "test"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-dir", required=True)
    parser.add_argument("--paper-dir", required=True)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    final_dir = os.path.abspath(args.final_dir)
    paper_dir = os.path.abspath(args.paper_dir)
    os.makedirs(paper_dir, exist_ok=True)
    doc_counts = {}
    docs_by_split = {}
    doc_meta = {}
    with open(os.path.join(final_dir, "per_doc_metrics.jsonl"), "r",
              encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            method = row["method"]
            doc_id = row["doc_id"]
            doc_counts.setdefault(method, {})[doc_id] = row["counts"]
            split = row["split"]
            docs_by_split.setdefault(split, set()).add(doc_id)
            doc_meta[doc_id] = {
                "split": split,
                "engineering_dev": bool(row.get("engineering_dev"))}
    dev_eng = sorted(
        d for d in docs_by_split.get("dev", set())
        if doc_meta[d]["engineering_dev"])
    dev_other = sorted(
        d for d in docs_by_split.get("dev", set())
        if not doc_meta[d]["engineering_dev"])
    categories_docs = {
        "train": sorted(docs_by_split.get("train", set())),
        "dev": sorted(docs_by_split.get("dev", set())),
        "dev_engineering": dev_eng,
        "dev_other": dev_other,
        "test": sorted(docs_by_split.get("test", set())),
    }
    records = {}
    with open(os.path.join(final_dir, "record_summaries.jsonl"), "r",
              encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records[(row["method"], row["doc_id"])] = row
    all_docs = sorted(doc_meta)
    paired_usable = set()
    for doc_id in all_docs:
        c = records.get(("amo_deid_no_safety_net", doc_id))
        d = records.get(("amo_deid", doc_id))
        if not c or not d:
            continue
        if c.get("status") != "ok" or d.get("status") != "ok":
            continue
        ch = list(c.get("audit_trace_hashes") or [])
        dh = list(d.get("audit_trace_hashes") or [])
        if ch and dh and ch == dh:
            paired_usable.add(doc_id)
    original_b1000 = load_json(os.path.join(
        final_dir, "bootstrap_paired_summary.json"))
    old_reps = rfa.BOOTSTRAP_REPLICATES
    old_seed = rfa.BOOTSTRAP_SEED
    rfa.BOOTSTRAP_REPLICATES = int(args.replicates)
    rfa.BOOTSTRAP_SEED = int(args.seed)
    started = time.time()
    try:
        new_result = rfa.bootstrap_analysis(
            categories_docs, doc_counts, paired_usable, doc_meta)
    finally:
        rfa.BOOTSTRAP_REPLICATES = old_reps
        rfa.BOOTSTRAP_SEED = old_seed
    elapsed = round(time.time() - started, 2)
    new_result["elapsed_sec"] = elapsed
    new_result["source_final_dir"] = os.path.relpath(
        final_dir, ROOT).replace("\\", "/")
    new_result["paired_usable_docs"] = len(paired_usable)
    new_result["note"] = (
        "Same frozen per-document official counts, same paired-document "
        "clustering and seed as original B=1000; expanding to B=5000 for "
        "stability recheck only; original B=1000 file left untouched.")
    new_path = os.path.join(paper_dir, "tab_bootstrap_b5000.json")
    with open(new_path, "w", encoding="utf-8") as handle:
        json.dump(new_result, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    # 稳定性比较
    rows = []
    max_shift = 0.0
    sign_conclusion_changes = []
    for category in SPLITS:
        comps_new = new_result["categories"].get(category, {}).get(
            "comparisons", {})
        for comp, new_comp in comps_new.items():
            old_comp = original_b1000["categories"].get(
                category, {}).get("comparisons", {}).get(comp, {})
            for metric in rfa.BOOTSTRAP_METRICS:
                new_m = new_comp.get("metrics", {}).get(metric)
                old_m = old_comp.get("metrics", {}).get(metric)
                if not new_m or not old_m:
                    continue
                old_lo, old_hi = old_m["pooled_ci95"]
                new_lo, new_hi = new_m["pooled_ci95"]
                shift = max(abs(new_lo - old_lo), abs(new_hi - old_hi))
                max_shift = max(max_shift, shift)
                def sig(lo, hi):
                    return lo > 0 or hi < 0
                same_sig = sig(old_lo, old_hi) == sig(new_lo, new_hi)
                if not same_sig:
                    sign_conclusion_changes.append(
                        "{}/{}/{}".format(category, comp, metric))
                rows.append({
                    "category": category,
                    "comparison": comp,
                    "metric": metric,
                    "n_docs": new_m.get("n_docs"),
                    "point_pooled_difference_b1000": old_m[
                        "pooled_difference"],
                    "ci_low_b1000": old_lo,
                    "ci_high_b1000": old_hi,
                    "point_pooled_difference_b5000": new_m[
                        "pooled_difference"],
                    "ci_low_b5000": new_lo,
                    "ci_high_b5000": new_hi,
                    "ci_endpoint_max_abs_shift": round(shift, 6),
                    "excludes_zero_b1000": sig(old_lo, old_hi),
                    "excludes_zero_b5000": sig(new_lo, new_hi),
                    "conclusion_same": same_sig,
                    "per_doc_mean_diff_b1000": old_m[
                        "per_doc_mean_difference"],
                    "per_doc_ci_low_b1000": old_m["per_doc_mean_ci95"][0],
                    "per_doc_ci_high_b1000": old_m["per_doc_mean_ci95"][1],
                    "per_doc_mean_diff_b5000": new_m[
                        "per_doc_mean_difference"],
                    "per_doc_ci_low_b5000": new_m["per_doc_mean_ci95"][0],
                    "per_doc_ci_high_b5000": new_m["per_doc_mean_ci95"][1],
                    "pooled_bootstrap_p_two_sided_b5000": new_m.get(
                        "pooled_bootstrap_p_two_sided"),
                })
    stability = {
        "seed": int(args.seed),
        "original_replicates": old_reps,
        "new_replicates": int(args.replicates),
        "paired_usable_docs": len(paired_usable),
        "elapsed_sec": elapsed,
        "point_estimates_identical": all(
            r["point_pooled_difference_b1000"] ==
            r["point_pooled_difference_b5000"] for r in rows),
        "max_ci_endpoint_abs_shift": round(max_shift, 6),
        "pretest_note": "original B=1000 output preserved untouched at final/bootstrap_paired_summary.json",
        "rows": len(rows),
        "ci_exclusion_conclusion_changes": sign_conclusion_changes,
        "conclusions_stable": len(sign_conclusion_changes) == 0,
    }
    stability_path = os.path.join(
        paper_dir, "tab_bootstrap_b5000_vs_b1000_stability.json")
    with open(stability_path, "w", encoding="utf-8") as handle:
        json.dump(stability, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    csv_path = os.path.join(
        paper_dir, "table_tab_bootstrap_b5000_vs_b1000.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    md_path = os.path.join(
        paper_dir, "table_tab_bootstrap_stability_test.md")
    key_metrics = ["token_f1", "recall_direct", "recall_quasi"]
    lines = [
        "# TAB paired bootstrap stability check (test, B=1000 vs B=5000)",
        "",
        "- seed={}；original B={}（保留于 final/bootstrap_paired_summary.json）；"
        "extension B={}；paired usable docs={}；"
        "max absolute CI endpoint shift across all categories/comparisons/metrics"
        " = {:.6f}；CI exclusion conclusion changes = {}.".format(
            args.seed, old_reps, args.replicates, len(paired_usable),
            max_shift, len(sign_conclusion_changes)),
        "",
        "| comparison | metric | B=1000 Δ [95% CI] | B=5000 Δ [95% CI] | max CI shift | same conclusion |",
        "|---|---|---|---|---:|---|",
    ]
    for r in rows:
        if r["category"] != "test" or r["metric"] not in key_metrics:
            continue
        lines.append(
            "| {} | {} | {:.6f} [{:.6f}, {:.6f}] | {:.6f} [{:.6f}, {:.6f}] | "
            "{:.6f} | {} |".format(
                r["comparison"], r["metric"],
                r["point_pooled_difference_b1000"],
                r["ci_low_b1000"], r["ci_high_b1000"],
                r["point_pooled_difference_b5000"],
                r["ci_low_b5000"], r["ci_high_b5000"],
                r["ci_endpoint_max_abs_shift"], r["conclusion_same"]))
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(json.dumps({
        "elapsed_sec": elapsed,
        "rows": len(rows),
        "paired_usable_docs": len(paired_usable),
        "point_estimates_identical": stability["point_estimates_identical"],
        "max_ci_endpoint_abs_shift": round(max_shift, 6),
        "conclusions_stable": stability["conclusions_stable"],
        "ci_exclusion_conclusion_changes": sign_conclusion_changes,
        "outputs": {
            "bootstrap_b5000": os.path.relpath(new_path, ROOT).replace("\\", "/"),
            "stability": os.path.relpath(stability_path, ROOT).replace("\\", "/"),
            "stability_csv": os.path.relpath(csv_path, ROOT).replace("\\", "/"),
            "stability_md": os.path.relpath(md_path, ROOT).replace("\\", "/"),
        },
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
