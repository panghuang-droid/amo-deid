"""Build paper-ready result tables and English sections from frozen outputs.

No API calls. Reads original run artifacts read-only and writes only paper/.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amo_deid.tab_loader import load_tab  # noqa: E402
from tools.run_tab_full_api import METHODS, SPLIT_ORDER, SPLIT_PATHS  # noqa: E402
from tools.run_tab_smoke_api import gold_mention_stats  # noqa: E402
from tools.run_tab_smoke_api import aggregate_gold_mention_stats  # noqa: E402

METHOD_ORDER = [
    "fixed_typed_mask", "fixed_delete", "single_op_pseudonymize",
    "multi_op_no_audit", "amo_deid_no_safety_net", "amo_deid"]
PRETEST_METHOD_ORDER = [
    "fixed_typed_mask", "single_op_pseudonymize", "multi_op_no_audit",
    "amo_deid_no_safety_net", "amo_deid"]
ASQ_METHOD_ORDER = PRETEST_METHOD_ORDER
METRIC_ORDER = [
    "token_recall", "mention_recall", "token_precision",
    "token_f1", "recall_direct", "recall_quasi"]
KEY_METRICS = ["token_f1", "recall_direct", "recall_quasi"]


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("empty csv rows for {}".format(path))
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, lines: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")


def md_table(headers: List[str], rows: List[List[Any]]) -> List[str]:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(
                 ["---" if i == 0 else "---:" for i in range(len(headers))]
             ) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return lines


def pooled_metrics(doc_ids: List[str], doc_counts: Dict[str, Dict[str, Any]],
                   method: str) -> Dict[str, float]:
    sum_keys = ["tr_num", "tr_den", "mr_num", "mr_den",
                "tp_num", "tp_den", "ep_d_num", "ep_d_den",
                "ep_q_num", "ep_q_den"]
    sums = {k: 0.0 for k in sum_keys}
    for doc_id in doc_ids:
        counts = doc_counts[method][doc_id]
        for key in sum_keys:
            sums[key] += float(counts.get(key, 0.0))
    tr = sums["tr_num"] / sums["tr_den"] if sums["tr_den"] else 0.0
    mr = sums["mr_num"] / sums["mr_den"] if sums["mr_den"] else 0.0
    tp = sums["tp_num"] / sums["tp_den"] if sums["tp_den"] else 0.0
    rd = sums["ep_d_num"] / sums["ep_d_den"] if sums["ep_d_den"] else 0.0
    rq = sums["ep_q_num"] / sums["ep_q_den"] if sums["ep_q_den"] else 0.0
    f1 = 2 * tr * tp / (tr + tp) if (tr + tp) else 0.0
    return {
        "token_recall": tr, "mention_recall": mr,
        "token_precision": tp, "token_f1": f1,
        "recall_direct": rd, "recall_quasi": rq}


def build_tab_tables(paper_dir: str, final_dir: str) -> Dict[str, Any]:
    summary = load_json(os.path.join(final_dir, "summary.json"))
    b5000 = load_json(os.path.join(paper_dir, "tab_bootstrap_b5000.json"))
    doc_counts: Dict[str, Dict[str, Any]] = {m: {} for m in METHODS}
    doc_meta = {}
    with open(os.path.join(final_dir, "per_doc_metrics.jsonl"), "r",
              encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_counts[row["method"]][row["doc_id"]] = row["counts"]
            doc_meta[row["doc_id"]] = {
                "split": row["split"],
                "engineering_dev": bool(row.get("engineering_dev"))}
    records = {}
    with open(os.path.join(final_dir, "record_summaries.jsonl"), "r",
              encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records[(row["method"], row["doc_id"])] = row
    docs_by_split: Dict[str, List[str]] = {
        "train": [], "dev": [], "test": []}
    for doc_id, meta in sorted(doc_meta.items()):
        if meta["split"] in docs_by_split:
            docs_by_split[meta["split"]].append(doc_id)
    paired_set = set()
    for doc_id in sorted(doc_meta):
        c = records.get(("amo_deid_no_safety_net", doc_id))
        d = records.get(("amo_deid", doc_id))
        if not c or not d:
            continue
        if c.get("status") != "ok" or d.get("status") != "ok":
            continue
        ch = list(c.get("audit_trace_hashes") or [])
        dh = list(d.get("audit_trace_hashes") or [])
        if ch and dh and ch == dh:
            paired_set.add(doc_id)
    train_cc = [d for d in docs_by_split["train"] if d in paired_set]
    paper_sets = {
        "train_complete_case": train_cc,
        "dev_auxiliary": docs_by_split["dev"],
        "test_primary": docs_by_split["test"],
    }
    # 复核 pooled counts 与 frozen official 评价一致（test/dev）
    for split_key, category in (("dev_auxiliary", "dev"),
                                ("test_primary", "test")):
        for method in METHODS:
            pooled = pooled_metrics(
                paper_sets[split_key], doc_counts, method)
            official = summary["official_evaluation"][category][method]
            official_key = {
                "recall_direct": "recall_direct_entities",
                "recall_quasi": "recall_quasi_entities",
            }
            for metric in METRIC_ORDER:
                key = official_key.get(metric, metric)
                if abs(pooled[metric] - float(official[key])) > 2e-5:
                    raise SystemExit(
                        "pooled mismatch {} {}/{} {} {} vs {}".format(
                            split_key, method, metric, pooled[metric],
                            official[key]))
    official_tables = {}
    for split_key, row_label in (
            ("train_complete_case", "train_completecase_1012"),
            ("dev_auxiliary", "dev_aux_127"),
            ("test_primary", "test_primary_127")):
        doc_ids = paper_sets[split_key]
        rows = []
        for method in METHODS:
            metrics = pooled_metrics(doc_ids, doc_counts, method)
            row = {
                "split": split_key, "method": method,
                "n_evaluated": len(doc_ids),
                "n_missing": 0,
            }
            row.update({m: round(metrics[m], 6) for m in METRIC_ORDER})
            rows.append(row)
        official_tables[split_key] = rows
        write_csv(os.path.join(
            paper_dir, "table_tab_official_metrics_{}.csv".format(
                row_label)), rows)
        md = [
            "# TAB official metrics — {} (n={})".format(
                split_key, len(doc_ids)),
            "",
            "Real spaCy/tab-official evaluation (TAB evaluation.py); "
            "no shims. Test = primary independent evaluation; "
            "dev = auxiliary; train = complete-case paired subset "
            "(C and D both successful with identical audit trace; "
            "1012/1014 train docs; 2 truncated C failures excluded).",
            "",
        ]
        table_rows = []
        for row in rows:
            table_rows.append([
                row["method"], row["n_evaluated"]] +
                ["{:.6f}".format(row[m]) for m in METRIC_ORDER])
        md += md_table(
            ["Method", "n"] + METRIC_ORDER, table_rows)
        write_text(os.path.join(
            paper_dir, "table_tab_official_metrics_{}.md".format(
                row_label)), md)
    # 论文主表：TAB test 127
    core_tab_rows = official_tables["test_primary"]
    write_csv(os.path.join(paper_dir, "table_tab_test_official_metrics.csv"),
              core_tab_rows)
    md = [
        "# Table: TAB test (n=127) official token-level utility and privacy",
        "",
        "Independent TAB test split; all 127 test documents completed for all "
        "six methods; real spaCy official evaluation, no shims. Metrics are "
        "defined in TAB's official evaluation and are not directly comparable "
        "to ASQ-PHI or the self-built NER test definitions.",
        "",
    ]
    md += md_table(
        ["Method", "n", "Token recall", "Mention recall",
         "Token precision", "Token F1", "DIRECT recall", "QUASI recall"],
        [[r["method"], r["n_evaluated"]] +
         ["{:.4f}".format(r[m]) for m in METRIC_ORDER]
         for r in core_tab_rows])
    write_text(os.path.join(paper_dir, "table_tab_test_official_metrics.md"),
               md)
    # Bootstrap test / train complete-case / dev auxiliary (key 3 metrics)
    boot_rows_all = []
    for split_key, category in (("train_complete_case", "train"),
                                ("dev_auxiliary", "dev"),
                                ("test_primary", "test")):
        cat = b5000["categories"][category]
        for comp, comp_data in sorted(cat["comparisons"].items()):
            for metric in METRIC_ORDER:
                m = comp_data["metrics"][metric]
                row = {
                    "split": split_key,
                    "category_in_bootstrap_json": category,
                    "comparison": comp,
                    "metric": metric,
                    "n_docs": m["n_docs"],
                    "method_a": m["method_a"],
                    "method_b": m["method_b"],
                    "method_a_pooled": m["method_a_pooled"],
                    "method_b_pooled": m["method_b_pooled"],
                    "pooled_difference": m["pooled_difference"],
                    "pooled_ci95_low": m["pooled_ci95"][0],
                    "pooled_ci95_high": m["pooled_ci95"][1],
                    "pooled_bootstrap_p_two_sided": m[
                        "pooled_bootstrap_p_two_sided"],
                    "per_doc_mean_difference": m[
                        "per_doc_mean_difference"],
                    "per_doc_mean_ci95_low": m["per_doc_mean_ci95"][0],
                    "per_doc_mean_ci95_high": m["per_doc_mean_ci95"][1],
                    "replicates": b5000["replicates"],
                    "seed": b5000["seed"],
                }
                boot_rows_all.append(row)
    write_csv(os.path.join(
        paper_dir, "table_tab_paired_bootstrap_all_b5000.csv"),
        boot_rows_all)
    for split_key, label, n_label in (
            ("test_primary", "test", 127),
            ("dev_auxiliary", "dev", 127),
            ("train_complete_case", "train_completecase", 1012)):
        rows = [r for r in boot_rows_all if r["split"] == split_key]
        md = [
            "# TAB paired cluster bootstrap — {} (n={}, B=5000, seed=20261230)".format(
                label, n_label),
            "",
            "Document/case is the cluster; paired resampling within category; "
            "percentile 95% CI; frozen per-document official counts; "
            "B=5000 stability extension; original B=1000 preserved in "
            "final/bootstrap_paired_summary.json. Delta = AMO-DeID (D) minus "
            "comparator; negative for leak/residual not shown here; "
            "positive for recall/F1 means higher AMO-DeID.",
            "",
        ]
        md += md_table(
            ["Comparison", "Metric", "n", "A pooled", "B pooled",
             "Pooled Δ", "Pooled 95% CI", "Per-doc mean Δ",
             "Per-doc mean 95% CI"],
            [[r["comparison"], r["metric"], r["n_docs"],
              "{:.4f}".format(r["method_a_pooled"]),
              "{:.4f}".format(r["method_b_pooled"]),
              "{:.4f}".format(r["pooled_difference"]),
              "[{:.4f}, {:.4f}]".format(
                  r["pooled_ci95_low"], r["pooled_ci95_high"]),
              "{:.4f}".format(r["per_doc_mean_difference"]),
              "[{:.4f}, {:.4f}]".format(
                  r["per_doc_mean_ci95_low"],
                  r["per_doc_mean_ci95_high"])]
             for r in rows])
        write_text(os.path.join(
            paper_dir, "table_tab_paired_bootstrap_{}_b5000.md".format(
                label)), md)
    # NO_MASK for test/dev/train_cc
    docs_text = {}
    for split in SPLIT_ORDER:
        for doc in load_tab(SPLIT_PATHS[split]):
            docs_text[doc["doc_id"]] = doc
    nomask_rows = []
    for split_key, doc_ids in paper_sets.items():
        for method in METHODS:
            stats = [gold_mention_stats(
                docs_text[d],
                records[(method, d)].get("masked_original_spans", []))
                for d in doc_ids]
            agg = aggregate_gold_mention_stats(stats)
            row = {
                "split": split_key, "method": method,
                "n_evaluated": len(doc_ids),
                "no_mask_alteration_rate": round(
                    agg.get("no_mask_alteration_rate", 0.0), 6),
                "confidential_no_mask_altered_rate": round(
                    agg.get("confidential_no_mask_altered_rate", 0.0), 6),
                "confidential_required_untouched_rate": round(
                    agg.get("confidential_required_untouched_rate", 0.0),
                    6),
                "no_mask_altered_any": agg.get("no_mask_altered_any"),
                "no_mask_mentions": agg.get("no_mask_mentions"),
                "confidential_no_mask_altered": agg.get(
                    "confidential_no_mask_altered"),
                "confidential_no_mask": agg.get("confidential_no_mask"),
                "confidential_required_untouched": agg.get(
                    "confidential_required_untouched"),
                "confidential_required": agg.get("confidential_required"),
            }
            nomask_rows.append(row)
    # validate test/dev against frozen gold aggregate
    for split_key, category in (("dev_auxiliary", "dev"),
                                ("test_primary", "test")):
        for method in METHODS:
            row = next(r for r in nomask_rows if r["split"] == split_key
                       and r["method"] == method)
            official = summary["gold_mention_stats"][category][method]
            for key in ("no_mask_alteration_rate",
                        "confidential_no_mask_altered_rate",
                        "confidential_required_untouched_rate"):
                if abs(row[key] - float(official[key])) > 1e-5:
                    raise SystemExit(
                        "nomask mismatch {} {} {}".format(
                            split_key, method, key))
    write_csv(os.path.join(paper_dir, "table_tab_no_mask_all_splits.csv"),
              nomask_rows)
    main_nm = [r for r in nomask_rows if r["split"] == "test_primary"]
    md = [
        "# Table: TAB test NO_MASK and confidential-attribute diagnostics (n=127)",
        "",
        "NO_MASK altered = proportion of gold NO_MASK/confidential spans "
        "altered by the system; confidential NO_MASK altered and confidential "
        "required untouched are gold-annotation diagnostics, not a claim of "
        "legal compliance.",
        "",
    ]
    md += md_table(
        ["Method", "n", "NO_MASK altered", "Confidential NO_MASK altered",
         "Confidential required untouched"],
        [[r["method"], r["n_evaluated"],
          "{:.4f}".format(r["no_mask_alteration_rate"]),
          "{:.4f}".format(r["confidential_no_mask_altered_rate"]),
          "{:.4f}".format(r["confidential_required_untouched_rate"])]
         for r in main_nm])
    write_text(os.path.join(paper_dir, "table_tab_no_mask_test.md"), md)
    # Candidate quality from per-doc details (restricted to paper_sets)
    candidate_rows_raw = {}
    with open(os.path.join(
            final_dir, "candidate_quality_details.jsonl"), "r",
            encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                candidate_rows_raw[(row["method"], row["doc_id"])] = row
    cand_rows = []
    for split_key, doc_ids in paper_sets.items():
        for method in METHODS:
            status = collections.Counter()
            quality = collections.Counter()
            action = collections.Counter()
            issue = collections.Counter()
            for doc_id in doc_ids:
                row = candidate_rows_raw.get((method, doc_id))
                if not row:
                    continue
                status.update(row.get("new_span_status_counts", {}))
                quality.update(row.get("accepted_new_span_text_quality", {}))
                action.update(row.get("suggestion_target_action_counts", {}))
                issue.update(row.get("issue_category_counts", {}))
            cand_rows.append({
                "split": split_key, "method": method,
                "n_docs": len(doc_ids),
                "accepted_total": status.get("accepted", 0),
                "accepted_exact_gold_mention_text": quality.get(
                    "accepted_exact_gold_mention_text", 0),
                "accepted_partial_gold_mention_text": quality.get(
                    "accepted_partial_gold_mention_text", 0),
                "accepted_not_matching_gold_required_text": quality.get(
                    "accepted_not_matching_gold_required_text", 0),
                "invalid_status": status.get("invalid", 0),
                "invalid_span": status.get("invalid_span", 0),
                "overlap_rejected": status.get("overlap_rejected", 0),
                "duplicate": status.get("duplicate", 0),
                "out_of_scope": status.get("out_of_scope", 0),
                "issue_residual_direct": issue.get("residual_direct", 0),
                "issue_quasi_risk": issue.get("quasi_risk", 0),
                "issue_hard_negative": issue.get("hard_negative", 0),
            })
    write_csv(os.path.join(paper_dir, "table_tab_candidate_quality.csv"),
              cand_rows)
    test_cand = [r for r in cand_rows if r["split"] == "test_primary"]
    md = [
        "# Table: TAB test candidate quality (n=127)",
        "",
        "New accepted spans classified against gold TAB mentions; "
        "`invalid status` is the parser/authority invalid count (0), while "
        "`invalid span` is the status code for invalid span candidates; "
        "overlap_rejected includes rejected overlap candidates. Fixed "
        "baselines have no audit candidates (all zeros).",
        "",
    ]
    md += md_table(
        ["Method", "Accepted", "Exact TP", "Partial", "Misadd",
         "Invalid", "Invalid span", "Overlap rejected", "Duplicate"],
        [[r["method"], r["accepted_total"],
          r["accepted_exact_gold_mention_text"],
          r["accepted_partial_gold_mention_text"],
          r["accepted_not_matching_gold_required_text"],
          r["invalid_status"], r["invalid_span"],
          r["overlap_rejected"], r["duplicate"]]
         for r in test_cand])
    write_text(os.path.join(paper_dir, "table_tab_candidate_quality_test.md"),
               md)
    # C/D trace + safety net by split
    safety_rows = []
    safety = summary["safety_net_and_trace"]
    for split_key, doc_ids in paper_sets.items():
        category = {"train_complete_case": "train",
                    "dev_auxiliary": "dev",
                    "test_primary": "test"}[split_key]
        s = safety["by_split"].get(category, {})
        safety_rows.append({
            "split": split_key,
            "docs": len(doc_ids),
            "c_successful": sum(
                1 for d in doc_ids
                if records.get(("amo_deid_no_safety_net", d), {}).get(
                    "status") == "ok"),
            "c_failed": sum(
                1 for d in doc_ids
                if ("amo_deid_no_safety_net", d) in records and
                records.get(("amo_deid_no_safety_net", d), {}).get(
                    "status") != "ok"),
            "d_successful": sum(
                1 for d in doc_ids
                if records.get(("amo_deid", d), {}).get("status") == "ok"),
            "d_missing": sum(
                1 for d in doc_ids
                if ("amo_deid", d) not in records),
            "paired_trace_consistent_docs": sum(
                1 for d in doc_ids if d in paired_set),
            "d_safety_net_trigger_docs": s.get(
                "d_safety_net_trigger_docs", 0),
            "d_safety_net_actions": s.get("d_safety_net_actions", 0),
            "c_safety_net_actions": s.get("c_safety_net_actions", 0),
            "paired_result_changed_total": s.get(
                "paired_result_changed_total", 0),
            "paired_result_changed_with_safety_net": s.get(
                "paired_result_changed_with_safety_net", 0),
        })
    write_csv(os.path.join(
        paper_dir, "table_tab_cd_trace_safety_net.csv"), safety_rows)
    md = [
        "# Table: TAB C/D shared audit trace and safety-net independent contribution",
        "",
        "C = amo_deid_no_safety_net (both safety nets off); "
        "D = amo_deid (direct/quasi safety nets on); D reuses C's cached "
        "audit responses and never issues a separate model request.",
        "",
    ]
    md += md_table(
        ["Split", "Docs", "C ok", "C failed", "D ok", "D missing",
         "Paired trace-consistent", "D safety-net trigger docs",
         "D safety-net actions", "Paired result changed (safety net)"],
        [[r["split"], r["docs"], r["c_successful"], r["c_failed"],
          r["d_successful"], r["d_missing"],
          r["paired_trace_consistent_docs"],
          r["d_safety_net_trigger_docs"], r["d_safety_net_actions"],
          r["paired_result_changed_with_safety_net"]]
         for r in safety_rows])
    md += [
        "",
        "Overall status is **incomplete**: 1266/1268 C/D trace-consistent "
        "pairs; 2 train documents failed C with finish_reason=length twice "
        "under frozen retry=1 and were not replayed for D. "
        "Safety-net independent contribution was zero (0 triggers, 0 changes).",
    ]
    write_text(os.path.join(
        paper_dir, "table_tab_cd_trace_safety_net.md"), md)
    return {
        "summary": summary, "b5000": b5000, "docs_text": docs_text,
        "records": records, "doc_counts": doc_counts,
        "paired_set": paired_set, "paper_sets": paper_sets,
        "official_tables": official_tables,
        "bootstrap_rows": boot_rows_all,
        "no_mask_rows": nomask_rows, "candidate_rows": cand_rows,
        "safety_rows": safety_rows,
    }


def build_coverage_cost_tables(paper_dir: str, final_dir: str) -> Dict[str, Any]:
    summary = load_json(os.path.join(final_dir, "summary.json"))
    meta = summary["run_meta"]
    failures = load_json(os.path.join(final_dir, "failures.json"))
    api = summary["api_summary"]
    phases = api["phases"]
    coverage_rows = []
    for split in ("train", "dev", "test"):
        s = summary["split_stats"][split]
        coverage_rows.append({
            "split": split, "docs": s["docs"],
            "planned_method_docs": s["expected_method_docs"],
            "present_method_docs": s["completed_method_docs"],
            "successful_method_docs": s["successful_method_docs"],
            "failed_method_docs": s["failed_method_docs"],
            "missing_method_docs": s["missing_method_docs"],
            "c_success": s["by_method"]["amo_deid_no_safety_net"]["success"],
            "c_failed": s["by_method"]["amo_deid_no_safety_net"]["failed"],
            "d_success": s["by_method"]["amo_deid"]["success"],
            "d_missing": s["by_method"]["amo_deid"]["missing"],
            "paired_trace_consistent": summary["safety_net_and_trace"][
                "by_split"].get(split, {}).get("paired_docs", 0),
            "status": "incomplete" if split == "train" else "complete",
        })
    coverage_rows.append({
        "split": "overall", "docs": 1268,
        "planned_method_docs": 7608,
        "present_method_docs": 7606,
        "successful_method_docs": 7604,
        "failed_method_docs": 2,
        "missing_method_docs": 2,
        "c_success": 1266, "c_failed": 2,
        "d_success": 1266, "d_missing": 2,
        "paired_trace_consistent": 1266,
        "status": meta["status"],
    })
    write_csv(os.path.join(paper_dir, "table_tab_coverage_failures.csv"),
              coverage_rows)
    failure_rows = []
    for row in failures["current_unresolved"]:
        failure_rows.append({
            "doc_id": row["doc_id"], "split": row["split"],
            "method": row["method"], "status": row.get("status"),
            "stop_reason": row.get("stop_reason"),
            "error_summary": ("finish_reason=length persisted after one "
                              "frozen compact retry; no trace saved"),
        })
    write_csv(os.path.join(
        paper_dir, "table_tab_unresolved_failures.csv"), failure_rows)
    cost_rows = []
    phase_defs = [
        ("original_partial_before_resume",
         phases["original_partial_before_resume"]),
        ("resume_paid_c", phases["resume_paid_c"]),
        ("resume_offline_d", phases["resume_offline_d"]),
        ("cumulative_full_task", phases["cumulative_full_task"]),
    ]
    for name, p in phase_defs:
        usage = p.get("usage") or {}
        cost_rows.append({
            "phase": name,
            "call_attempts": p.get("total_call_attempts"),
            "accounted_usage_calls": p.get("accounted_usage_calls"),
            "successful_calls": p.get("successful_calls"),
            "failed_calls": p.get("failed_calls"),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "cost_cny_frozen_price": usage.get("cost_cny", 0.0),
        })
    prior = phases["prior_engineering_debug_separate"]
    prior_breakdown = prior.get("breakdown", []) or []
    cost_rows.append({
        "phase": "prior_engineering_debug_separate",
        "call_attempts": prior.get("total_calls"),
        "accounted_usage_calls": prior.get("total_calls"),
        "successful_calls": "—",
        "failed_calls": "—",
        "prompt_tokens": sum(
            int(x.get("prompt_tokens", 0)) for x in prior_breakdown),
        "completion_tokens": sum(
            int(x.get("completion_tokens", 0)) for x in prior_breakdown),
        "cost_cny_frozen_price": prior.get("total_cost_cny"),
    })
    write_csv(os.path.join(paper_dir, "table_tab_phase_costs.csv"), cost_rows)
    md = [
        "# Table: TAB coverage, truncation failures, and phase cost accounting",
        "",
        "**Frozen status: incomplete.** 1266/1268 valid trace-consistent C/D "
        "pairs; 2 train documents (`001-70931`, `001-96951`) had C fail with "
        "`finish_reason=length` twice under frozen `audit_compact_retries=1`; "
        "D was not fabricated for them. Test (127/127) and dev (127/127) are "
        "complete; train is analysed as 1012 complete-case paired documents.",
        "",
        "## Coverage",
        "",
    ]
    md += md_table(
        ["Split", "Docs", "Planned method-docs", "Present", "Successful",
         "Failed", "Missing", "C ok", "C failed", "D ok", "D missing",
         "Paired trace", "Status"],
        [[r["split"], r["docs"], r["planned_method_docs"],
          r["present_method_docs"], r["successful_method_docs"],
          r["failed_method_docs"], r["missing_method_docs"],
          r["c_success"], r["c_failed"], r["d_success"], r["d_missing"],
          r["paired_trace_consistent"], r["status"]]
         for r in coverage_rows])
    md += [
        "",
        "Unresolved failures: "
        + "; ".join("{} ({} {})".format(
            r["doc_id"], r["split"], r["method"]) for r in failure_rows),
        "",
        "## Phase cost accounting",
        "",
    ]
    md += md_table(
        ["Phase", "Call attempts", "Accounted usage calls",
         "Successful calls", "Failed calls", "Prompt tokens",
         "Completion tokens", "Cost (CNY, frozen unit price)"],
        [[r["phase"], r["call_attempts"], r["accounted_usage_calls"],
          r["successful_calls"], r["failed_calls"], r["prompt_tokens"],
          r["completion_tokens"],
          "—" if r["cost_cny_frozen_price"] is None
          else "{:.6f}".format(float(r["cost_cny_frozen_price"]))]
         for r in cost_rows])
    md += [
        "",
        "Costs are converted at frozen unit prices of CNY 1 / CNY 2 per "
        "million prompt / completion tokens and are **not** the DeepSeek "
        "provider invoice. Prior engineering debugging cost (176 calls; "
        "CNY 1.409292 at frozen unit prices) is recorded separately and is "
        "not mixed into the TAB full-task cumulative total. Actual provider "
        "billing is not available from these files.",
        "",
        "Cumulative hard caps: `max-calls=2800` (cumulative attempts 2597; "
        "accounted calls 2537) and `max-cost-cny=20` (frozen-price total "
        "CNY 14.969791); neither cap was exceeded.",
    ]
    write_text(os.path.join(
        paper_dir, "table_tab_coverage_failures_cost.md"), md)
    return {"coverage_rows": coverage_rows, "cost_rows": cost_rows,
            "failure_rows": failure_rows}


def build_pretest_core(paper_dir: str, pre_dir: str) -> Dict[str, Any]:
    summary = load_json(os.path.join(pre_dir, "summary.json"))
    utility_path = os.path.join(
        ROOT, "analysis", "utility",
        "20261230T185606_test100_realner_frozen_api", "utility.csv")
    utility = {}
    with open(utility_path, "r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            utility[row["method"]] = row
    paired = load_json(os.path.join(
        ROOT, "analysis", "paired",
        "20261230T185606_test100_realner_frozen_api", "paired.json"))
    candidate_path = os.path.join(
        ROOT, "analysis", "paired",
        "20261230T185606_test100_realner_frozen_api", "candidates.csv")
    candidate_counts = collections.Counter()
    covers_fn = 0
    with open(candidate_path, "r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            candidate_counts[row["verdict"]] += 1
            if str(row.get("covers_initial_fn", "")).strip().lower() in (
                    "true", "1", "yes"):
                covers_fn += 1
    rows = []
    for method in PRETEST_METHOD_ORDER:
        m = summary["summary"][method]
        u = utility[method]
        rows.append({
            "method": method, "n_docs": m["n_docs"],
            "doc_hard_leak": round(m["doc_hard_leak_rate"], 6),
            "doc_hard_leak_ci_low": round(m["doc_hard_leak_ci_low"], 6),
            "doc_hard_leak_ci_high": round(m["doc_hard_leak_ci_high"], 6),
            "direct_residual": round(m["direct_residual_rate_mean"], 6),
            "quasi_residual": round(m["quasi_residual_rate_mean"], 6),
            "hard_negative_alteration_rate": round(
                m["hard_negative_alteration_rate_mean"], 6),
            "real_ie_strict_precision": float(u["strict_precision"]),
            "real_ie_strict_recall": float(u["strict_recall"]),
            "real_ie_strict_f1": float(u["strict_f1"]),
            "strict_f1_delta_vs_raw": float(u["strict_f1_delta_vs_raw"]),
            "real_ie_lenient_f1": float(u["lenient_f1"]),
            "clinical_term_preservation": float(u["term_preservation"]),
            "candidate_new_span_accepted": m.get(
                "new_span_accepted_total", 0),
            "unsafe_detected_direct": "{}/{}".format(
                m.get("unsafe_detected_direct_total", "—"),
                m.get("detected_direct_total", "—")),
        })
    write_csv(os.path.join(paper_dir, "table_core_pretest_realner.csv"), rows)
    md = [
        "# Core Table 1: Self-built synthetic clinical corpus — real-NER "
        "frozen test (n=100 documents, 50 virtual-patient clusters)",
        "",
        "Data: `pre-corpus-v3` test split; detector: real frozen NER "
        "`obi/deid_roberta_i2b2` (`ner-deid-obi-i2b2-v1@557152273204b0a2`) "
        "with 15% FP / 10% FN noise injection; config `amo-deid-config-0.2.2` / "
        "`audit-prompt-v4` / `llm-auditor-v3`; seed 7; L2; utility evaluated "
        "with frozen real IE model `models/ie_finetune_pre_v1` (strict "
        "token-aligned evaluator; raw undeidentified strict F1 = 0.6509). "
        "The endpoint `doc_hard_leak` and strict IE F1 are specific to this "
        "dataset and evaluator and are not pooled with ASQ-PHI or TAB.",
        "",
    ]
    md += md_table(
        ["Method", "n", "doc_hard_leak (95% CI)", "direct residual",
         "quasi residual", "Real IE strict F1", "Strict F1 Δ vs raw",
         "Hard-negative altered", "Accepted new spans"],
        [[r["method"], r["n_docs"],
          "{:.3f} [{:.3f}, {:.3f}]".format(
              r["doc_hard_leak"], r["doc_hard_leak_ci_low"],
              r["doc_hard_leak_ci_high"]),
          "{:.4f}".format(r["direct_residual"]),
          "{:.4f}".format(r["quasi_residual"]),
          "{:.4f}".format(r["real_ie_strict_f1"]),
          "{:+.4f}".format(r["strict_f1_delta_vs_raw"]),
          "{:.4f}".format(r["hard_negative_alteration_rate"]),
          r["candidate_new_span_accepted"]]
         for r in rows])
    md += [
        "",
        "Paired clustered bootstrap (vp_id clusters=50, B=5000, seed=7): "
        "AMO-DeID vs fixed_typed_mask `doc_hard_leak` difference −0.320 "
        "[−0.410, −0.230]; strict IE F1 difference −0.0546 [−0.0837, −0.0278]; "
        "AMO-DeID vs raw strict F1 −0.0010 [−0.0356, +0.0343] (CI includes 0). "
        "Thus privacy improves over fixed masking, but AMO-DeID does not "
        "outperform fixed masking on strict utility in this test; do not "
        "claim simultaneous privacy–utility improvement over all baselines.",
        "",
        "AMO candidate audit: accepted {} new spans = exact typed TP {} + "
        "type-mismatch {} + boundary extension {} + self-referential false-new "
        "{} + non-PHI false-new {}; covered {} initial FN. "
        "Source: `analysis/paired/20261230T185606_test100_realner_frozen_api/"
        "candidates.csv`; utility: `analysis/utility/"
        "20261230T185606_test100_realner_frozen_api/utility.csv`.".format(
            sum(candidate_counts.values()),
            candidate_counts.get("exact_typed", 0),
            candidate_counts.get("exact_type_mismatch", 0),
            candidate_counts.get("boundary_extend", 0),
            candidate_counts.get("derived_text_false_new", 0),
            candidate_counts.get("nonphi_false_new", 0), covers_fn),
        "",
        "Run cost: 110 API calls; 124,291 prompt / 112,034 completion tokens; "
        "CNY 0.348359 at frozen unit prices (not provider bill).",
    ]
    write_text(os.path.join(
        paper_dir, "table_core_pretest_realner.md"), md)
    return {"summary": summary, "rows": rows, "utility": utility,
            "paired": paired, "candidate_counts": dict(candidate_counts),
            "covers_fn": covers_fn}


def build_asq_core(paper_dir: str, asq_dir: str) -> Dict[str, Any]:
    summary = load_json(os.path.join(asq_dir, "summary.json"))
    rows = []
    for method in ASQ_METHOD_ORDER:
        m = summary["summary"][method]
        rows.append({
            "method": method, "n_docs": m["n_docs"],
            "doc_hard_leak": round(m["doc_hard_leak_rate"], 6),
            "doc_hard_leak_ci_low": round(m["doc_hard_leak_ci_low"], 6),
            "doc_hard_leak_ci_high": round(m["doc_hard_leak_ci_high"], 6),
            "direct_residual": round(m["direct_residual_rate_mean"], 6),
            "quasi_residual": round(m["quasi_residual_rate_mean"], 6),
            "detected_direct_leak_rate": round(
                m["detected_direct_leak_rate_mean"], 6),
            "hard_negative_alteration_rate": round(
                m["hard_negative_alteration_rate_mean"], 6),
            "dictionary_proxy_ie_f1": round(m["ie_f1_mean"], 6),
            "clinical_term_recall_proxy": round(
                m["clinical_term_recall_mean"], 6),
            "new_span_proposed": m.get("new_span_proposed_total", 0),
            "new_span_accepted": m.get("new_span_accepted_total", 0),
            "new_span_invalid_span": m.get("new_span_invalid_span_total", 0),
            "new_span_overlap_rejected": m.get(
                "new_span_overlap_rejected_total", 0),
            "new_span_duplicate": m.get(
                "new_span_duplicate_rejected_total", 0),
            "new_span_out_of_scope": m.get(
                "new_span_out_of_scope_total", 0),
            "calls": summary["cost"]["calls"],
            "cost_cny_run_level": summary["cost"]["cost_cny"],
        })
    write_csv(os.path.join(paper_dir, "table_core_asq_phi_1051.csv"), rows)
    md = [
        "# Core Table 2: ASQ-PHI independent clinical pressure test (n=1051)",
        "",
        "Synthetic English clinical queries: 832 PHI-positive documents and "
        "219 hard-negative documents; frozen independent test set, not used "
        "for training, prompt tuning, threshold or operator selection. "
        "Detector: rule detector v0 with 15% FP / 10% FN noise injection; "
        "detection P=0.504, R=0.353, F1=0.415 (descriptive only, not a "
        "research endpoint). Config `amo-deid-config-0.2.2` / "
        "`audit-prompt-v4` / `llm-auditor-v3`; seed 7; L2. Utility is a "
        "dictionary-proxy extractor and is not a real clinical IE model; it "
        "does not discriminate methods here and must not be reported as "
        "preserved clinical utility.",
        "",
    ]
    md += md_table(
        ["Method", "n", "doc_hard_leak (95% CI)", "direct residual",
         "quasi residual", "hard-negative altered",
         "Dictionary-proxy IE F1 (non-discriminative)",
         "New spans proposed / accepted / overlap-rejected"],
        [[r["method"], r["n_docs"],
          "{:.4f} [{:.4f}, {:.4f}]".format(
              r["doc_hard_leak"], r["doc_hard_leak_ci_low"],
              r["doc_hard_leak_ci_high"]),
          "{:.4f}".format(r["direct_residual"]),
          "{:.4f}".format(r["quasi_residual"]),
          "{:.4f}".format(r["hard_negative_alteration_rate"]),
          "{:.4f}".format(r["dictionary_proxy_ie_f1"]),
          "{} / {} / {}".format(
              r["new_span_proposed"], r["new_span_accepted"],
              r["new_span_overlap_rejected"])]
         for r in rows])
    md += [
        "",
        "AMO-DeID vs fixed_typed_mask point differences: `doc_hard_leak` "
        "−0.7184, direct residual −0.3870, quasi residual −0.3026; "
        "hard-negative alteration difference 0.0000; dictionary-proxy IE F1 "
        "difference 0.0000 (non-discriminative). Paired difference CIs were "
        "not produced in the original frozen ASQ-PHI run and are not "
        "fabricated here; method-level 95% CIs for `doc_hard_leak` are "
        "reported in the table. Audit candidate accounting: 1,774 proposed, "
        "1,764 accepted, 0 invalid, 10 overlap-rejected, 0 duplicate, "
        "0 out-of-scope. Run cost: 976 calls; 850,191 prompt / 528,760 "
        "completion tokens; CNY 1.907711 at frozen unit prices (not provider "
        "bill).",
        "",
        "Evaluation definitions are ASQ-PHI-specific and are not pooled with "
        "the real-NER test or TAB test.",
    ]
    write_text(os.path.join(paper_dir, "table_core_asq_phi_1051.md"), md)
    return {"summary": summary, "rows": rows}


def build_overview(paper_dir: str) -> None:
    md = [
        "# Three core result tables: common index and evaluation-definition guardrails",
        "",
        "The three core tables are kept separate because the datasets use "
        "different detectors, evaluators, utility tasks and privacy endpoints. "
        "No pooled overall metric is computed across datasets.",
        "",
        "| Core table | Dataset | n | Evaluation track | Privacy endpoint "
        "| Utility endpoint |",
        "|---|---|---:|---|---|---|",
        "| Core Table 1 (`table_core_pretest_realner.md`) | Self-built "
        "synthetic clinical corpus, test split (`pre-corpus-v3`) | 100 docs "
        "(50 virtual-patient clusters) | Real frozen NER detector with noise; "
        "shared frozen detections; audit-augmented track | Document-level "
        "hard direct-identifier leak (`doc_hard_leak`), direct/quasi residual "
        "rates; clustered bootstrap (vp_id, B=5000, seed=7) | Frozen real IE "
        "model (`models/ie_finetune_pre_v1`), strict token-aligned F1 (+ "
        "lenient sensitivity) |",
        "| Core Table 2 (`table_core_asq_phi_1051.md`) | ASQ-PHI independent "
        "synthetic clinical pressure test | 1051 queries (832 PHI positive, "
        "219 hard negatives) | Rule detector v0 + noise; shared detections; "
        "audit-augmented track | `doc_hard_leak`, direct/quasi residual, "
        "hard-negative alteration; method-level 95% CIs; no paired "
        "difference CI in frozen run | Dictionary-proxy IE F1 only "
        "(non-discriminative; not evidence of utility preservation) |",
        "| Core Table 3 (`table_core_03_tab_test127.md`) | TAB (ECHR "
        "judgments; non-clinical external transfer), test split | 127 test "
        "documents (127/127 complete) | TAB rule detector; frozen detections; "
        "real spaCy official TAB evaluation, no shims | TAB official DIRECT "
        "/ QUASI recall and token recall/precision/F1; paired document-level "
        "clustered bootstrap (B=5000, seed=20261230) | TAB official token "
        "recall / precision / F1 (extractive masking utility); not clinical "
        "IE |",
        "",
        "Cross-dataset synthesis statement (no pooled numbers): the three "
        "tables should be cited side by side as complementary evidence with "
        "different endpoints; they must not be summed, averaged, or merged "
        "into a single overall privacy or utility score. The TAB run remains "
        "`incomplete` at the 1268-document full-task level (1266/1268 valid "
        "C/D pairs; 2 train truncation failures), while TAB test is complete "
        "(127/127) and serves as the primary TAB independent evaluation.",
    ]
    write_text(os.path.join(paper_dir, "core_three_tables_overview.md"), md)


def main() -> int:
    final_dir = os.path.join(
        ROOT, "runs", "20261230T212454_tab_full1268_config023_v2b_api",
        "resume_20261230T221449", "final")
    pre_dir = os.path.join(
        ROOT, "runs", "20261230T185606_test100_realner_frozen_api")
    asq_dir = os.path.join(
        ROOT, "runs", "20261230T164015_asq1051_v1_api")
    paper_dir = os.path.join(ROOT, "paper")
    os.makedirs(paper_dir, exist_ok=True)
    tab = build_tab_tables(paper_dir, final_dir)
    cov = build_coverage_cost_tables(paper_dir, final_dir)
    pre = build_pretest_core(paper_dir, pre_dir)
    asq = build_asq_core(paper_dir, asq_dir)
    build_overview(paper_dir)
    # TAB test core table 3 (copy/rename from official test table)
    test_rows = tab["official_tables"]["test_primary"]
    write_csv(os.path.join(paper_dir, "table_core_03_tab_test127.csv"),
              test_rows)
    md = [
        "# Core Table 3: TAB test (n=127) — non-clinical external transfer",
        "",
        "TAB (European Court of Human Rights judgments) test split; 127/127 "
        "test documents completed for all six methods; real spaCy/TAB "
        "official evaluation without shims. Config `amo-deid-config-0.2.3` / "
        "`audit-prompt-v5-compact-batched` / "
        "`llm-auditor-v4-compact-batched` / `audit-schema-v2-compact` / "
        "`audit-trace-v2-batched`; batch_size=40, max_tokens=4096, "
        "retries=1; L2; frozen detections. TAB is non-clinical external "
        "transfer, not clinical validation.",
        "",
    ]
    md += md_table(
        ["Method", "n", "Token recall", "Mention recall",
         "Token precision", "Token F1", "DIRECT recall", "QUASI recall"],
        [[r["method"], r["n_evaluated"]] +
         ["{:.4f}".format(r[m]) for m in METRIC_ORDER]
         for r in test_rows])
    md += [
        "",
        "Paired document-cluster bootstrap (B=5000, seed=20261230): AMO-DeID "
        "vs fixed_typed_mask token F1 +0.0598 [0.0499, 0.0708], DIRECT "
        "recall +0.0787 [0.0434, 0.1198], QUASI recall +0.1713 "
        "[0.1417, 0.2032]; AMO-DeID vs C (no safety net) all differences 0.0 "
        "[0.0, 0.0]. Full six-method test metrics are in this table; full "
        "paired differences are in `table_tab_paired_bootstrap_test_b5000.md`.",
    ]
    write_text(os.path.join(paper_dir, "table_core_03_tab_test127.md"), md)
    print(json.dumps({
        "paper_dir": os.path.relpath(paper_dir, ROOT).replace("\\", "/"),
        "tables_written": len([n for n in os.listdir(paper_dir)
                               if n.endswith((".md", ".csv"))]),
        "tab_coverage": cov["coverage_rows"],
        "pretest_rows": len(pre["rows"]),
        "asq_rows": len(asq["rows"]),
        "pretest_candidates": pre["candidate_counts"],
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
