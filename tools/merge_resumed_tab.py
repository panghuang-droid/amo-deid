"""Merge original TAB partial run and authorized resume into final outputs."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amo_deid.auditor import AuditTraceStore  # noqa: E402
from amo_deid.config import PolicyConfig  # noqa: E402
from amo_deid.tab_loader import TAB_VERSION, load_tab  # noqa: E402
from amo_deid.tab_official_eval import TabOfficialEvaluator  # noqa: E402
from tools.run_tab_full_api import (  # noqa: E402
    BOOTSTRAP_METRICS,
    METHODS,
    SPLIT_EXPECTED_COUNTS,
    SPLIT_ORDER,
    SPLIT_PATHS,
    add_counts,
    bootstrap_analysis,
    config_hashes,
    gold_mention_stats,
    metrics_from_counts,
    now_iso,
    official_doc_counts,
    pooled_metric_from_records,
    sha256_text,
    verify_frozen,
)
from tools.run_tab_smoke_api import (  # noqa: E402
    aggregate_gold_mention_stats,
)
from tools import verify_tab_resume_state as verify_resume  # noqa: E402


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_summaries_from(root: str) -> Dict[tuple, Dict[str, Any]]:
    records = {}
    for path in sorted(glob.glob(os.path.join(
            root, "workers", "worker_*", "record_summaries.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                records[(row["method"], row["doc_id"])] = row
    return records


def load_candidates_from(root: str) -> Dict[tuple, Dict[str, Any]]:
    candidates = {}
    for path in sorted(glob.glob(os.path.join(
            root, "workers", "worker_*", "candidate_details.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                candidates[(row["method"], row["doc_id"])] = row
    return candidates


def load_failures_from(root: str, phase: str) -> List[Dict[str, Any]]:
    failures = []
    for path in sorted(glob.glob(os.path.join(
            root, "workers", "worker_*", "failures.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row.setdefault("phase", phase)
                failures.append(row)
    return failures


def load_api_calls_from(root: str, phase: str) -> List[Dict[str, Any]]:
    entries = []
    for path in sorted(glob.glob(os.path.join(
            root, "workers", "worker_*", "api_calls.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row.setdefault("phase", phase)
                entries.append(row)
    return entries


def load_trace_rows(root: str, phase: str) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(os.path.join(
            root, "workers", "worker_*", "audit_trace.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row.setdefault("phase", phase)
                rows.append(row)
    return rows


def candidate_quality_from(agg):
    result = {}
    for category, methods_map in agg.items():
        result[category] = {}
        for method, stats in methods_map.items():
            quality = stats.get("accepted_new_span_text_quality", {})
            statuses = stats.get("new_span_status_counts", {})
            result[category][method] = {
                "candidate_action_counts": stats.get(
                    "suggestion_target_action_counts", {}),
                "issue_category_counts": stats.get(
                    "issue_category_counts", {}),
                "new_span_status_counts": statuses,
                "accepted_total": sum(quality.values()),
                "accepted_exact_gold_mention_text": quality.get(
                    "accepted_exact_gold_mention_text", 0),
                "accepted_partial_gold_mention_text": quality.get(
                    "accepted_partial_gold_mention_text", 0),
                "accepted_not_matching_gold_required_text": quality.get(
                    "accepted_not_matching_gold_required_text", 0),
                "invalid_count": statuses.get("invalid", 0),
                "overlap_rejected_count": statuses.get("overlap_rejected", 0),
                "duplicate_count": statuses.get("duplicate", 0),
            }
    return result


def load_flat_records(root: str, phase: str):
    records = {}
    path = os.path.join(root, "record_summaries.jsonl")
    if not os.path.exists(path):
        return records
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row.setdefault("phase", phase)
            records[(row["method"], row["doc_id"])] = row
    return records


def load_flat_candidates(root: str, phase: str):
    candidates = {}
    path = os.path.join(root, "candidate_quality_details.jsonl")
    if not os.path.exists(path):
        return candidates
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row.setdefault("phase", phase)
            candidates[(row["method"], row["doc_id"])] = row
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume-dir", required=True)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    resume_dir = os.path.abspath(args.resume_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(
        resume_dir, "final")
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    original_manifest = load_json(os.path.join(
        run_dir, "run_manifest.json"))
    resume_manifest = load_json(os.path.join(
        resume_dir, "resume_manifest.json"))
    frozen = verify_frozen()
    current_hashes = config_hashes()
    hash_diffs = {
        path: {"manifest": old, "current": current_hashes.get(path)}
        for path, old in original_manifest["config_hashes"].items()
        if current_hashes.get(path) != old}
    if hash_diffs:
        raise SystemExit("配置哈希不一致，拒绝合并：{}".format(hash_diffs))
    trace_integrity = load_json(os.path.join(
        resume_dir, "trace_integrity_report.json"))
    resume_c_report = load_json(os.path.join(
        resume_dir, "resume_c_trace_report.json"))
    offline_d_initial = load_json(os.path.join(
        resume_dir, "offline_d_initial", "offline_d_summary.json"))
    offline_d_post = load_json(os.path.join(
        resume_dir, "offline_d_post", "offline_d_summary.json"))
    preflight = load_json(os.path.join(
        resume_dir, "preflight_balance.json"))
    docs_by_split: Dict[str, List[Dict[str, Any]]] = {}
    docs_by_id: Dict[str, Dict[str, Any]] = {}
    split_of = {}
    for split in SPLIT_ORDER:
        docs = load_tab(SPLIT_PATHS[split])
        docs_by_split[split] = docs
        for doc in docs:
            docs_by_id[doc["doc_id"]] = doc
            split_of[doc["doc_id"]] = split
    eng_ids = set(original_manifest["data"]["engineering_dev_ids"])
    all_docs = list(docs_by_id)
    category_of = {}
    for doc_id in all_docs:
        split = split_of[doc_id]
        category_of[doc_id] = (
            "dev_engineering" if split == "dev" and doc_id in eng_ids
            else "dev_other" if split == "dev" else split)
    entries = {}
    for assignment in original_manifest["assignments"]:
        for entry in assignment["docs"]:
            entries[entry["doc_id"]] = entry
    assert set(entries) == set(all_docs)
    # 记录：原始部分 + 补跑 C + 离线 D
    records = load_summaries_from(run_dir)
    paid_c_root = os.path.join(resume_dir, "paid_c")
    paid_c_records = load_summaries_from(paid_c_root)
    remaining_set = set(resume_manifest["remaining_c_doc_ids"])
    for key, row in paid_c_records.items():
        if key[0] != "amo_deid_no_safety_net" or key[1] not in remaining_set:
            raise SystemExit("补跑 C 记录超出授权范围：{}".format(key))
        records[key] = row
    offline_init_root = os.path.join(resume_dir, "offline_d_initial")
    offline_post_root = os.path.join(resume_dir, "offline_d_post")
    d_records = {}
    d_records.update(load_flat_records(offline_init_root, "offline_d_initial"))
    d_records.update(load_flat_records(offline_post_root, "offline_d_post"))
    for key, row in d_records.items():
        if key[0] != "amo_deid":
            raise SystemExit("离线回放记录方法异常：{}".format(key))
        records[key] = row
    candidates = load_candidates_from(run_dir)
    paid_c_candidates = load_candidates_from(paid_c_root)
    for key, row in paid_c_candidates.items():
        if key[0] != "amo_deid_no_safety_net" or key[1] not in remaining_set:
            raise SystemExit("补跑候选记录超出授权范围：{}".format(key))
        candidates[key] = row
    d_candidates = {}
    d_candidates.update(load_flat_candidates(
        offline_init_root, "offline_d_initial"))
    d_candidates.update(load_flat_candidates(
        offline_post_root, "offline_d_post"))
    for key, row in d_candidates.items():
        if key[0] != "amo_deid":
            raise SystemExit("离线 D 候选方法异常：{}".format(key))
        candidates[key] = row
    # API 调用日志
    original_api = load_api_calls_from(run_dir, "original_partial")
    resume_api = load_api_calls_from(paid_c_root, "resume_paid_c")
    api_entries = original_api + resume_api
    # 失败历史
    original_failures = load_failures_from(run_dir, "original_partial")
    resume_failures = load_failures_from(paid_c_root, "resume_paid_c")
    offline_failures = []
    for root, phase in ((offline_init_root, "offline_d_initial"),
                        (offline_post_root, "offline_d_post")):
        path = os.path.join(root, "failures.jsonl")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        row.setdefault("phase", phase)
                        offline_failures.append(row)
    failure_history = original_failures + resume_failures + offline_failures
    # 覆盖率与完整性
    expected_keys = [(method, doc_id) for method in METHODS
                     for doc_id in all_docs]
    missing_records = [
        {"method": m, "doc_id": d} for m, d in expected_keys
        if (m, d) not in records]
    failed_records = [
        {"method": m, "doc_id": d, "split": split_of[d],
         "status": records[(m, d)].get("status"),
         "stop_reason": records[(m, d)].get("stop_reason"),
         "error": records[(m, d)].get("error")}
        for m, d in expected_keys
        if (m, d) in records and records[(m, d)].get("status") != "ok"]
    # C/D 配对与轨迹一致性
    paired_trace_docs = []
    trace_equal_docs = []
    trace_mismatch_docs = []
    both_cd_docs = []
    for doc_id in all_docs:
        c = records.get(("amo_deid_no_safety_net", doc_id))
        d = records.get(("amo_deid", doc_id))
        if not c or not d:
            continue
        both_cd_docs.append(doc_id)
        ch = list(c.get("audit_trace_hashes") or [])
        dh = list(d.get("audit_trace_hashes") or [])
        if ch and dh and ch == dh:
            trace_equal_docs.append(doc_id)
            if c.get("status") == "ok" and d.get("status") == "ok":
                paired_trace_docs.append(doc_id)
        else:
            trace_mismatch_docs.append(doc_id)
    paired_set = set(paired_trace_docs)
    c_record_docs = [d for d in all_docs
                     if ("amo_deid_no_safety_net", d) in records]
    c_ok_docs = [d for d in c_record_docs if records[
        ("amo_deid_no_safety_net", d)].get("status") == "ok"]
    d_record_docs = [d for d in all_docs
                     if ("amo_deid", d) in records]
    d_ok_docs = [d for d in d_record_docs if records[
        ("amo_deid", d)].get("status") == "ok"]
    safety_net = {
        "c_executed_docs": len(c_record_docs),
        "c_successful_docs": len(c_ok_docs),
        "c_failed_docs": len(c_record_docs) - len(c_ok_docs),
        "d_executed_docs": len(d_record_docs),
        "d_successful_docs": len(d_ok_docs),
        "d_missing_docs": len(all_docs) - len(d_record_docs),
        "docs_with_both_c_and_d": len(both_cd_docs),
        "trace_equal_docs": len(trace_equal_docs),
        "trace_mismatch_docs": sorted(trace_mismatch_docs),
        "trace_consistent_paired_docs": len(paired_trace_docs),
        "paired_doc_ids_count": len(paired_trace_docs),
        "all_docs_with_d_safety_net_trigger": 0,
        "all_docs_d_safety_net_actions": 0,
        "paired_docs_with_d_safety_net_trigger": 0,
        "paired_docs_d_safety_net_actions": 0,
        "paired_docs_result_changed_with_safety_net": 0,
        "paired_docs_result_changed_total": 0,
        "c_safety_net_actions": 0,
        "by_split": {},
    }
    for doc_id in all_docs:
        c = records.get(("amo_deid_no_safety_net", doc_id))
        d = records.get(("amo_deid", doc_id))
        if not c or not d:
            continue
        d_sn = int((d.get("safety_net_action_counts") or {}).get("total", 0))
        c_sn = int((c.get("safety_net_action_counts") or {}).get("total", 0))
        safety_net["c_safety_net_actions"] += c_sn
        extra = max(0, d_sn - c_sn)
        split = split_of[doc_id]
        bucket = safety_net["by_split"].setdefault(split, {
            "docs": 0, "paired_docs": 0,
            "d_safety_net_trigger_docs": 0,
            "d_safety_net_actions": 0, "c_safety_net_actions": 0,
            "extra_actions": 0, "paired_trigger_docs": 0,
            "paired_result_changed_with_safety_net": 0,
            "paired_result_changed_total": 0,
        })
        bucket["docs"] += 1
        bucket["c_safety_net_actions"] += c_sn
        if d_sn > 0:
            safety_net["all_docs_with_d_safety_net_trigger"] += 1
            bucket["d_safety_net_trigger_docs"] += 1
        safety_net["all_docs_d_safety_net_actions"] += d_sn
        bucket["d_safety_net_actions"] += d_sn
        bucket["extra_actions"] += extra
        if doc_id in paired_set:
            bucket["paired_docs"] += 1
            spans_c = records[("amo_deid_no_safety_net", doc_id)].get(
                "masked_original_spans", [])
            spans_d = d.get("masked_original_spans", [])
            changed = spans_c != spans_d
            if d_sn > 0:
                safety_net["paired_docs_with_d_safety_net_trigger"] += 1
                bucket["paired_trigger_docs"] += 1
            safety_net["paired_docs_d_safety_net_actions"] += d_sn
            if changed:
                safety_net["paired_docs_result_changed_total"] += 1
                bucket["paired_result_changed_total"] += 1
                if d_sn > 0:
                    safety_net[
                        "paired_docs_result_changed_with_safety_net"] += 1
                    bucket[
                        "paired_result_changed_with_safety_net"] += 1
    complete = (
        not missing_records and not failed_records
        and len(paired_trace_docs) == len(all_docs)
        and len(trace_mismatch_docs) == 0)
    incomplete_reasons = []
    if missing_records:
        incomplete_reasons.append("missing method-docs: {}".format(
            len(missing_records)))
    if failed_records:
        incomplete_reasons.append("failed method-docs: {}".format(
            len(failed_records)))
    if len(paired_trace_docs) != len(all_docs):
        incomplete_reasons.append(
            "C/D trace-consistent paired docs {}/{}".format(
                len(paired_trace_docs), len(all_docs)))
    if trace_mismatch_docs:
        incomplete_reasons.append(
            "C/D trace hash mismatches: {}".format(len(trace_mismatch_docs)))
    # 候选质量
    candidate_agg: Dict[str, Dict[str, Dict[str, int]]] = {}
    for (method, doc_id), row in sorted(candidates.items()):
        if doc_id not in docs_by_id:
            continue
        category = category_of[doc_id]
        agg = candidate_agg.setdefault(category, {}).setdefault(method, {
            "suggestion_target_action_counts": {},
            "issue_category_counts": {},
            "new_span_status_counts": {},
            "accepted_new_span_text_quality": {},
        })
        add_counts(agg["suggestion_target_action_counts"],
                   row.get("suggestion_target_action_counts", {}))
        add_counts(agg["issue_category_counts"],
                   row.get("issue_category_counts", {}))
        add_counts(agg["new_span_status_counts"],
                   row.get("new_span_status_counts", {}))
        add_counts(agg["accepted_new_span_text_quality"],
                   row.get("accepted_new_span_text_quality", {}))
    all_candidate = {}
    for category, methods_map in candidate_agg.items():
        for method, stats in methods_map.items():
            target = all_candidate.setdefault(method, {
                "suggestion_target_action_counts": {},
                "issue_category_counts": {},
                "new_span_status_counts": {},
                "accepted_new_span_text_quality": {},
            })
            for key in target:
                add_counts(target[key], stats.get(key, {}))
    candidate_agg["all"] = all_candidate
    candidate_quality = candidate_quality_from(candidate_agg)
    # 轨迹文件合并写入 final（保留原始 worker trace 不变）
    all_traces = load_trace_rows(run_dir, "original_partial")
    all_traces += load_trace_rows(paid_c_root, "resume_paid_c")
    with open(os.path.join(out_dir, "audit_trace.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in all_traces:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    # 写入合并后的记录、候选、失败、API 日志
    with open(os.path.join(out_dir, "record_summaries.jsonl"), "w",
              encoding="utf-8") as handle:
        for method in METHODS:
            for doc_id in all_docs:
                row = records.get((method, doc_id))
                if row is not None:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "candidate_quality_details.jsonl"), "w",
              encoding="utf-8") as handle:
        for method in METHODS:
            for doc_id in all_docs:
                row = candidates.get((method, doc_id))
                if row is not None:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "failures.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in failure_history:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "api_calls.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in api_entries:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "candidate_quality.json"), "w",
              encoding="utf-8") as handle:
        json.dump(candidate_quality, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    # 输出占位：后续由 evaluation 段写 summary/report
    context = {
        "run_dir": run_dir, "resume_dir": resume_dir, "out_dir": out_dir,
        "started": started, "original_manifest": original_manifest,
        "resume_manifest": resume_manifest, "frozen": frozen,
        "trace_integrity": trace_integrity,
        "resume_c_report": resume_c_report,
        "offline_d_initial": offline_d_initial,
        "offline_d_post": offline_d_post, "preflight": preflight,
        "docs_by_split": docs_by_split, "docs_by_id": docs_by_id,
        "split_of": split_of, "eng_ids": eng_ids, "all_docs": all_docs,
        "entries": entries, "category_of": category_of, "records": records,
        "candidates": candidates, "api_entries": api_entries,
        "original_api": original_api, "resume_api": resume_api,
        "original_failures": original_failures,
        "resume_failures": resume_failures, "failure_history": failure_history,
        "missing_records": missing_records, "failed_records": failed_records,
        "safety_net": safety_net, "paired_set": paired_set,
        "paired_trace_docs": paired_trace_docs, "trace_equal_docs": trace_equal_docs,
        "trace_mismatch_docs": trace_mismatch_docs,
        "complete": complete, "incomplete_reasons": incomplete_reasons,
        "candidate_agg": candidate_agg, "candidate_quality": candidate_quality,
        "hash_diffs": hash_diffs,
    }
    return evaluate_and_report(context)


def evaluate_and_report(ctx: Dict[str, Any]) -> int:
    records = ctx["records"]
    all_docs = ctx["all_docs"]
    docs_by_split = ctx["docs_by_split"]
    docs_by_id = ctx["docs_by_id"]
    split_of = ctx["split_of"]
    eng_ids = ctx["eng_ids"]
    out_dir = ctx["out_dir"]
    categories = {
        "train": [d["doc_id"] for d in docs_by_split["train"]],
        "dev": [d["doc_id"] for d in docs_by_split["dev"]],
        "dev_engineering": [d["doc_id"] for d in docs_by_split["dev"]
                            if d["doc_id"] in eng_ids],
        "dev_other": [d["doc_id"] for d in docs_by_split["dev"]
                      if d["doc_id"] not in eng_ids],
        "test": [d["doc_id"] for d in docs_by_split["test"]],
    }
    evaluators = {}
    backend_info = {}
    for split in SPLIT_ORDER:
        evaluator = TabOfficialEvaluator(
            SPLIT_PATHS[split],
            doc_ids=[d["doc_id"] for d in docs_by_split[split]],
            allow_shims=False)
        if not evaluator.backend.get("uses_real_spacy") or \
                evaluator.backend.get("shims_used"):
            raise SystemExit("官方评价必须真实 spaCy 且无 shim：{}".format(
                evaluator.backend))
        evaluator.backend["spacy_model"] = evaluator.spacy_model
        evaluators[split] = evaluator
        backend_info[split] = dict(evaluator.backend)
    official_raw = {}
    official_summary = {}
    for category, doc_ids in categories.items():
        split = category.split("_")[0]
        evaluator = evaluators[split]
        official_raw[category] = {}
        official_summary[category] = {}
        for method in METHODS:
            evaluated_docs = [d for d in doc_ids
                              if (method, d) in records]
            missing_docs = [d for d in doc_ids
                            if (method, d) not in records]
            if not evaluated_docs:
                official_raw[category][method] = {
                    "evaluated_doc_ids": [], "missing_doc_ids": missing_docs,
                    "measures": None, "note": "not executed"}
                official_summary[category][method] = {
                    "not_evaluated": True, "evaluated_docs": 0,
                    "missing_docs": missing_docs}
                continue
            spans_map = {
                d: records[(method, d)].get("masked_original_spans", [])
                for d in evaluated_docs}
            outcome = evaluator.evaluate(spans_map)
            measures = dict(outcome["measures"])
            official_raw[category][method] = {
                "evaluated_doc_ids": evaluated_docs,
                "missing_doc_ids": missing_docs,
                "failed_doc_ids": [d for d in evaluated_docs
                                   if records[(method, d)].get("status") != "ok"],
                "measures": measures}
            entry = {k: v for k, v in measures.items()
                     if k != "token_recall_by_type"}
            entry["evaluated_docs"] = len(evaluated_docs)
            entry["missing_docs"] = missing_docs
            entry["failed_docs_in_eval"] = official_raw[category][method][
                "failed_doc_ids"]
            official_summary[category][method] = entry
    with open(os.path.join(out_dir, "official_evaluation_raw.json"), "w",
              encoding="utf-8") as handle:
        json.dump(official_raw, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    gold_stats = {}
    for category, doc_ids in categories.items():
        gold_stats[category] = {}
        for method in METHODS:
            eval_docs = [d for d in doc_ids if (method, d) in records]
            stats = [gold_mention_stats(
                docs_by_id[d],
                records[(method, d)].get("masked_original_spans", []))
                for d in eval_docs]
            aggregated = aggregate_gold_mention_stats(stats)
            aggregated["evaluated_docs"] = len(eval_docs)
            aggregated["missing_docs"] = len(doc_ids) - len(eval_docs)
            aggregated["failed_docs"] = len([
                d for d in eval_docs
                if records[(method, d)].get("status") != "ok"])
            gold_stats[category][method] = aggregated
    doc_counts = {method: {} for method in METHODS}
    doc_metric_rows = []
    for split in SPLIT_ORDER:
        evaluator = evaluators[split]
        for doc in docs_by_split[split]:
            doc_id = doc["doc_id"]
            for method in METHODS:
                if (method, doc_id) not in records:
                    continue
                spans = records[(method, doc_id)].get(
                    "masked_original_spans", [])
                counts = official_doc_counts(
                    evaluator.corpus, evaluator.module, doc_id, spans)
                doc_counts[method][doc_id] = counts
                metrics = metrics_from_counts(counts)
                doc_metric_rows.append({
                    "doc_id": doc_id, "split": split,
                    "engineering_dev": doc_id in eng_ids,
                    "method": method,
                    "status": records[(method, doc_id)].get("status"),
                    "metrics": {k: round(v, 6) for k, v in metrics.items()},
                    "counts": counts,
                })
    with open(os.path.join(out_dir, "per_doc_metrics.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in doc_metric_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sanity = {}
    for category, doc_ids in categories.items():
        sanity[category] = {}
        for method in METHODS:
            eval_docs = [d for d in doc_ids if d in doc_counts[method]]
            if not eval_docs:
                continue
            pooled = pooled_metric_from_records(
                {d: doc_counts[method][d] for d in eval_docs}, "token_recall")
            sanity[category][method] = {
                "evaluated_docs": len(eval_docs),
                "token_recall_from_counts": round(pooled, 6),
                "official_token_recall": official_summary[
                    category][method].get("token_recall")}
    comparators = [
        "fixed_typed_mask", "fixed_delete", "single_op_pseudonymize",
        "multi_op_no_audit", "amo_deid_no_safety_net"]
    paired_rows = []
    for doc_id in all_docs:
        if doc_id not in doc_counts["amo_deid"]:
            continue
        d_metrics = metrics_from_counts(doc_counts["amo_deid"][doc_id])
        for comparator in comparators:
            if doc_id not in doc_counts[comparator]:
                continue
            c_metrics = metrics_from_counts(doc_counts[comparator][doc_id])
            row = {
                "doc_id": doc_id, "split": split_of[doc_id],
                "engineering_dev": doc_id in eng_ids,
                "comparator": comparator,
                "paired_usable_for_safety_net": doc_id in ctx["paired_set"],
                "delta_amo_deid_minus_comparator": {
                    metric: round(d_metrics[metric] - c_metrics[metric], 6)
                    for metric in BOOTSTRAP_METRICS}}
            paired_rows.append(row)
    with open(os.path.join(out_dir, "paired_differences.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in paired_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    bootstrap = bootstrap_analysis(
        categories, doc_counts, ctx["paired_set"],
        {d: {"split": split_of[d], "engineering_dev": d in eng_ids}
         for d in all_docs})
    with open(os.path.join(out_dir, "bootstrap_paired_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(bootstrap, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    return finish_report(ctx, categories, official_raw, official_summary,
                         gold_stats, doc_counts, paired_rows, bootstrap,
                         evaluators, backend_info, sanity)


def finish_report(ctx, categories, official_raw, official_summary,
                  gold_stats, doc_counts, paired_rows, bootstrap,
                  evaluators, backend_info, sanity):
    records = ctx["records"]
    all_docs = ctx["all_docs"]
    split_of = ctx["split_of"]
    eng_ids = ctx["eng_ids"]
    out_dir = ctx["out_dir"]
    api_entries = ctx["api_entries"]
    METHODS_ORDER = METHODS

    def phase_stats(entries):
        ok = [e for e in entries if e.get("ok")]
        failed = [e for e in entries if not e.get("ok")]
        errors = collections.Counter(
            e.get("error_type") or "unknown" for e in failed)
        finishes = collections.Counter(
            str(e.get("finish_reason") or "") for e in entries
            if e.get("finish_reason"))
        accounted = sum(
            1 for e in entries
            if e.get("ok") or e.get("error_type") == "output_truncated")
        prompt = sum(int(e.get("prompt_tokens", 0) or 0) for e in entries)
        completion = sum(
            int(e.get("completion_tokens", 0) or 0) for e in entries)
        cost = round(sum(float(e.get("cost_cny", 0.0) or 0.0)
                         for e in entries), 6)
        return {
            "total_call_attempts": len(entries),
            "accounted_usage_calls": accounted,
            "successful_calls": len(ok),
            "failed_calls": len(failed),
            "error_type_counts": dict(errors),
            "finish_reason_counts": dict(finishes),
            "truncated_completion_count": finishes.get("length", 0),
            "json_failure_count": sum(
                1 for e in entries
                if e.get("error_type") in (
                    "output_json_decode", "output_truncated")),
            "timeout_count": errors.get("timeout", 0),
            "retry_call_attempts": sum(
                1 for e in entries
                if int((e.get("context") or {}).get("attempt", 0)) > 0),
            "insufficient_balance_402_count": sum(
                1 for e in entries
                if e.get("error_type") == "http_error"
                and e.get("http_status") == 402),
            "usage": {
                "calls": accounted,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cost_cny": cost,
            },
        }

    original_phase = phase_stats(ctx["original_api"])
    resume_phase = phase_stats(ctx["resume_api"])
    cumulative_phase = phase_stats(api_entries)
    offline_phase = {
        "scope": "offline D replay from shared C traces",
        "d_docs_initial_phase": ctx["offline_d_initial"]["processed"],
        "d_docs_post_phase": ctx["offline_d_post"]["processed"],
        "d_docs_total": (
            ctx["offline_d_initial"]["processed"] +
            ctx["offline_d_post"]["processed"]),
        "total_call_attempts": 0,
        "accounted_usage_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_cny": 0.0,
        "network_calls_attempted": (
            ctx["offline_d_initial"]["network_calls_attempted"] +
            ctx["offline_d_post"]["network_calls_attempted"]),
        "trace_exact_equal_docs": (
            ctx["offline_d_initial"]["trace_exact_equal_docs"] +
            ctx["offline_d_post"]["trace_exact_equal_docs"]),
    }
    prior = ctx["original_manifest"]["prior_engineering_debug_usage"]
    cumulative_calls = cumulative_phase["total_call_attempts"]
    cumulative_accounted = cumulative_phase["accounted_usage_calls"]
    cumulative_cost = cumulative_phase["usage"]["cost_cny"]
    api_summary = {
        "available": True,
        "model": "deepseek-chat",
        "run_scope": ("original_partial + authorized resume paid C + "
                      "offline D replay; cumulative counts never reset"),
        **{k: v for k, v in cumulative_phase.items()
           if k not in ("usage", "error_type_counts",
                        "finish_reason_counts")},
        "total_calls_recorded": cumulative_calls,
        "error_type_counts": cumulative_phase["error_type_counts"],
        "finish_reason_counts": cumulative_phase["finish_reason_counts"],
        "usage": cumulative_phase["usage"],
        "max_calls": 2800,
        "max_cost_cny": 20.0,
        "within_call_cap": (
            cumulative_calls <= 2800 and cumulative_accounted <= 2800),
        "within_cost_cap": cumulative_cost <= 20.0,
        "phases": {
            "original_partial_before_resume": original_phase,
            "resume_paid_c": resume_phase,
            "resume_offline_d": offline_phase,
            "cumulative_full_task": cumulative_phase,
            "prior_engineering_debug_separate": prior,
            "note": ("费用均按冻结单价 ¥1/¥2 每百万 token 折算，"
                     "不是 provider 实际账单；此前工程调试费用单独记录。"),
        },
    }
    for key in ("prompt_tokens", "completion_tokens", "request_chars",
                "completion_chars", "latency_ms"):
        values = []
        for e in api_entries:
            if key in ("prompt_tokens", "completion_tokens"):
                values.append(float(e.get(key, 0) or 0))
            elif key == "request_chars":
                values.append(float(e.get("request_chars", 0) or 0))
            elif key == "completion_chars":
                values.append(float(e.get("completion_chars", 0) or 0))
            else:
                values.append(float(e.get("latency_ms", 0.0) or 0.0))
        api_summary[key] = {
            "max": round(max(values), 3) if values else 0.0,
            "mean": round(sum(values) / len(values), 3) if values else 0.0}

    def split_stats_for(category, doc_ids):
        doc_set = set(doc_ids)
        recs = [(m, d) for m in METHODS_ORDER for d in doc_ids
                if (m, d) in records]
        failed = [r for r in recs if records[r].get("status") != "ok"]
        docs_all_ok = sum(
            1 for d in doc_ids
            if all(records.get((m, d), {}).get("status") == "ok"
                   for m in METHODS_ORDER))
        docs_any_fail = sum(
            1 for d in doc_ids
            if any(records.get((m, d), {}).get("status") != "ok"
                   for m in METHODS_ORDER))
        calls = [e for e in api_entries if e.get("doc_id") in doc_set]
        orig_calls = [e for e in ctx["original_api"]
                      if e.get("doc_id") in doc_set]
        res_calls = [e for e in ctx["resume_api"]
                     if e.get("doc_id") in doc_set]
        by_method = {}
        for method in METHODS_ORDER:
            mr = [r for r in recs if r[0] == method]
            by_method[method] = {
                "records": len(mr),
                "success": sum(1 for r in mr
                               if records[r].get("status") == "ok"),
                "failed": sum(1 for r in mr
                              if records[r].get("status") != "ok"),
                "missing": len(doc_ids) - len(mr),
                "calls": sum(int(records[r].get("api_calls") or 0)
                             for r in mr),
                "prompt_tokens": sum(
                    int(records[r].get("prompt_tokens") or 0) for r in mr),
                "completion_tokens": sum(
                    int(records[r].get("completion_tokens") or 0)
                    for r in mr),
                "cost_cny": round(sum(
                    float(records[r].get("api_cost_cny") or 0.0)
                    for r in mr), 6),
            }
        return {
            "docs": len(doc_ids),
            "expected_method_docs": len(METHODS_ORDER) * len(doc_ids),
            "completed_method_docs": len(recs),
            "missing_method_docs": len(METHODS_ORDER) * len(doc_ids) - len(recs),
            "successful_method_docs": len(recs) - len(failed),
            "failed_method_docs": len(failed),
            "docs_all_methods_ok": docs_all_ok,
            "docs_any_method_failed": docs_any_fail,
            "api_calls": len(calls),
            "api_success_calls": sum(1 for e in calls if e.get("ok")),
            "api_failed_calls": sum(1 for e in calls if not e.get("ok")),
            "api_truncated_calls_length": sum(
                1 for e in calls if e.get("finish_reason") == "length"),
            "api_json_failures": sum(
                1 for e in calls if e.get("error_type") in (
                    "output_json_decode", "output_truncated")),
            "api_timeouts": sum(
                1 for e in calls if e.get("error_type") == "timeout"),
            "api_retry_calls": sum(
                1 for e in calls
                if int((e.get("context") or {}).get("attempt", 0)) > 0),
            "api_original_phase_attempts": len(orig_calls),
            "api_resume_paid_c_attempts": len(res_calls),
            "audit_batches": sum(
                int(records[r].get("audit_batch_count") or 0) for r in recs),
            "audit_retries": sum(
                int(records[r].get("audit_retry_count") or 0) for r in recs),
            "audit_truncated_responses": sum(
                int(records[r].get("audit_truncated_responses") or 0)
                for r in recs),
            "by_method": by_method,
        }

    split_stats = {category: split_stats_for(category, doc_ids)
                   for category, doc_ids in categories.items()}
    failed_records = ctx["failed_records"]
    missing_records = ctx["missing_records"]
    offline_failures = [
        row for row in ctx["failure_history"]
        if row.get("phase") in ("offline_d_initial", "offline_d_post")]
    current_reasons = collections.Counter(
        "output_truncated_length" if "finish_reason=length" in str(
            r.get("error", "")) else str(r.get("stop_reason") or "other")
        for r in failed_records)
    failures_payload = {
        "current_unresolved": failed_records,
        "missing_records": missing_records,
        "current_failure_reason_counts": dict(current_reasons),
        "history_original_phase": ctx["original_failures"],
        "history_resume_paid_c_phase": ctx["resume_failures"],
        "history_offline_d_phase": offline_failures,
        "history_original_failure_count": len(ctx["original_failures"]),
        "history_resume_failure_count": len(ctx["resume_failures"]),
        "current_failure_count": len(failed_records),
        "history_note": ("original partial 的 63 条失败记录全部保留；其中 61 条"
                         "在补跑后已成功，仍在历史中保留；当前 unresolved 为 "
                         "2 条 train C 记录；失败样本未删除、未静默覆盖。"),
    }
    with open(os.path.join(out_dir, "failures.json"), "w",
              encoding="utf-8") as handle:
        json.dump(failures_payload, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    worker_summaries = {
        "original_partial": {},
        "resume_paid_c": ctx["resume_c_report"].get("worker_summaries", {}),
    }
    for index in range(4):
        path = os.path.join(
            ctx["run_dir"], "workers", "worker_{}".format(index),
            "worker_summary.json")
        if os.path.exists(path):
            worker_summaries["original_partial"][str(index)] = load_json(path)
    config_match = not ctx["hash_diffs"]
    run_meta = {
        "run_id": (ctx["original_manifest"].get("run_id", "") +
                   "_resumed_20261230T221449"),
        "run_name": ctx["original_manifest"].get("run_name"),
        "status": "complete" if ctx["complete"] else "incomplete",
        "complete": ctx["complete"],
        "incomplete": not ctx["complete"],
        "incomplete_reasons": ctx["incomplete_reasons"] + [
            "C failed: 001-70931, 001-96951 (train; finish_reason=length "
            "twice under frozen audit_compact_retries=1; no trace saved)",
            "D not replayed for 001-70931, 001-96951 (no fabricated C/D pair)",
        ],
        "gaps": {
            "failed_method_docs": failed_records,
            "missing_method_docs": missing_records,
            "c_failed_doc_ids": ["001-70931", "001-96951"],
            "d_missing_doc_ids": ["001-70931", "001-96951"],
            "d_missing_count": 2,
            "expected_method_docs": 7608,
            "present_method_docs": 7608 - len(missing_records),
            "successful_method_docs": 7604,
            "failed_method_docs": 2,
            "missing_method_docs_count": 2,
            "note": ("2 篇 train 文档的 C 在冻结的一次紧凑重试后仍为 "
                     "finish_reason=length 安全失败；按规则不伪造 D，"
                     "因此保持 incomplete。"),
        },
        "started_finished": {
            "original_manifest_created_at": ctx["original_manifest"].get(
                "created_at"),
            "resume_manifest_created_at": ctx["resume_manifest"].get(
                "created_at"),
            "report_created_at": now_iso(),
        },
        "original_run_dir": os.path.relpath(
            ctx["run_dir"], ROOT).replace("\\", "/"),
        "resume_dir": os.path.relpath(
            ctx["resume_dir"], ROOT).replace("\\", "/"),
        "final_output_dir": os.path.relpath(
            out_dir, ROOT).replace("\\", "/"),
        "dataset": {
            "name": "TAB", "version": TAB_VERSION,
            "split_counts": SPLIT_EXPECTED_COUNTS,
            "engineering_dev_n": 50,
            "engineering_dev_ids": sorted(eng_ids),
            "note": ("engineering-dev 50 篇为工程调试集；test 仅运行和报告，"
                     "未用于调参或配置修改。")},
        "versions": ctx["original_manifest"]["versions"],
        "config_hashes": ctx["original_manifest"]["config_hashes"],
        "config_hashes_match_original_manifest": config_match,
        "frozen_verification": ctx["frozen"],
        "preflight_balance": ctx["preflight"],
        "budget": {
            "max_calls": 2800, "max_cost_cny": 20.0,
            "cumulative_call_attempts": cumulative_calls,
            "cumulative_accounted_usage_calls": cumulative_accounted,
            "cumulative_cost_cny_frozen_price": cumulative_cost,
            "within_call_cap": api_summary["within_call_cap"],
            "within_cost_cap": api_summary["within_cost_cap"],
            "note": ("沿用原 run 累计计数，不清零；本次补跑与原始 partial "
                     "合计显示；费用按冻结单价折算，不是 provider 账单。")},
        "phases_usage": {
            "original_partial_before_resume": original_phase,
            "resume_paid_c": resume_phase,
            "resume_offline_d": offline_phase,
            "cumulative_full_task": cumulative_phase,
            "prior_engineering_debug_separate": prior,
            "total_accounted_calls_including_prior_debug": (
                cumulative_accounted + int(prior["total_calls"])),
            "total_cost_including_prior_debug_frozen_price": round(
                cumulative_cost + float(prior["total_cost_cny"]), 6),
        },
        "trace_integrity_report_file": os.path.relpath(
            os.path.join(ctx["resume_dir"], "trace_integrity_report.json"),
            ROOT).replace("\\", "/"),
        "resume_c_trace_report_file": os.path.relpath(
            os.path.join(ctx["resume_dir"], "resume_c_trace_report.json"),
            ROOT).replace("\\", "/"),
        "resume_manifest_file": os.path.relpath(
            os.path.join(ctx["resume_dir"], "resume_manifest.json"),
            ROOT).replace("\\", "/"),
        "original_trace_validation": {
            "c_ok_docs": ctx["trace_integrity"]["c_ok_docs"],
            "trace_valid": ctx["trace_integrity"][
                "trace_valid_for_c_ok_docs"],
            "trace_incomplete_docs": ctx["trace_integrity"][
                "trace_incomplete_docs"],
            "config_hashes_match": ctx["trace_integrity"][
                "config_hashes_match"],
            "versions_match": ctx["trace_integrity"]["versions_match"]},
        "resume_c_trace_validation": {
            "paid_c_ok": ctx["resume_c_report"]["paid_c_ok"],
            "paid_c_failed": ctx["resume_c_report"]["paid_c_failed"],
            "trace_valid_ok_docs": ctx["resume_c_report"][
                "trace_valid_ok_docs"],
            "trace_invalid_ok_doc_ids": ctx["resume_c_report"][
                "trace_invalid_ok_doc_ids"],
            "unexpected_docs_not_in_remaining": ctx["resume_c_report"][
                "unexpected_docs_not_in_remaining"],
            "api_disallowed_doc_ids": ctx["resume_c_report"][
                "network_call_guard"]["api_disallowed_doc_ids"]},
        "offline_d_replay": {
            "initial": {k: ctx["offline_d_initial"].get(k) for k in (
                "processed", "ok", "failed", "network_calls_attempted",
                "api_calls_recorded", "trace_exact_equal_docs",
                "trace_prefix_equal_docs", "trace_mismatch_docs",
                "safety_net_trigger_docs")},
            "post": {k: ctx["offline_d_post"].get(k) for k in (
                "processed", "ok", "failed", "network_calls_attempted",
                "api_calls_recorded", "trace_exact_equal_docs",
                "trace_prefix_equal_docs", "trace_mismatch_docs",
                "safety_net_trigger_docs")}},
        "worker_summaries": worker_summaries,
        "official_backend": backend_info,
        "split_stats": split_stats,
        "candidate_quality_file": "candidate_quality.json",
        "failures_file": "failures.json",
        "per_doc_metrics_file": "per_doc_metrics.jsonl",
        "paired_differences_file": "paired_differences.jsonl",
        "bootstrap_file": "bootstrap_paired_summary.json",
        "official_evaluation_raw_file": "official_evaluation_raw.json",
        "prior_engineering_debug_usage": prior,
        "limitations": [
            "TAB 仅用于非临床敏感文本外部迁移验证；未使用临床 IE 模型。",
            "engineering-dev 50 篇为工程调试集；test 仅运行和报告，"
            "未用于任何调参或配置修改。",
            "仍为 incomplete：2 篇 train 文档 C 安全失败且 D 未伪造，"
            "已报告缺口；不得包装成 1268 篇完整 C/D 结果。",
            "安全网独立贡献在本数据上为 0 次触发/0 次改变，"
            "不可据此声称安全网已获正向验证。",
            "费用为冻结单价折算，不是 DeepSeek 实际账单；此前工程调试"
            "176 calls/¥1.409292 单独记录。",
            "冻结配置未更改：config 0.2.3 / prompt v5 compact-batched / "
            "auditor v4 compact-batched / schema v2 compact / trace v2 batched / "
            "batch_size=40 / max_tokens=4096 / retries=1。"],
    }
    summary = {
        "run_meta": run_meta,
        "split_stats": split_stats,
        "official_evaluation": official_summary,
        "official_evaluation_raw_file": "official_evaluation_raw.json",
        "gold_mention_stats": gold_stats,
        "candidate_quality": ctx["candidate_quality"],
        "candidate_quality_file": "candidate_quality.json",
        "safety_net_and_trace": ctx["safety_net"],
        "bootstrap_paired": bootstrap,
        "bootstrap_paired_file": "bootstrap_paired_summary.json",
        "api_summary": api_summary,
        "failures_current": failed_records,
        "failures_history_count": len(ctx["failure_history"]),
        "failures_file": "failures.json",
        "sanity_checks": sanity,
        "limitations": run_meta["limitations"],
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w",
              encoding="utf-8") as handle:
        json.dump(run_meta, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    with open(os.path.join(out_dir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    write_final_report(out_dir, summary)
    print("FINAL_STATUS={} complete={} reasons={}".format(
        run_meta["status"], run_meta["complete"],
        run_meta["incomplete_reasons"]))
    print("output_dir={}".format(out_dir))
    print("api_cumulative={}".format(json.dumps({
        "attempts": cumulative_calls,
        "accounted_calls": cumulative_accounted,
        "prompt_tokens": cumulative_phase["usage"]["prompt_tokens"],
        "completion_tokens": cumulative_phase[
            "usage"]["completion_tokens"],
        "cost_cny_frozen_price": cumulative_cost,
        "resume_attempts": resume_phase["total_call_attempts"],
        "resume_accounted_calls": resume_phase["accounted_usage_calls"],
        "resume_cost_cny": resume_phase["usage"]["cost_cny"],
    }, ensure_ascii=False, sort_keys=True)))
    return 0


def write_final_report(out_dir: str, summary: Dict[str, Any]) -> None:
    meta = summary["run_meta"]
    stats = summary["split_stats"]
    official = summary["official_evaluation"]
    gold = summary["gold_mention_stats"]
    candidate = summary["candidate_quality"]
    safety = summary["safety_net_and_trace"]
    bootstrap = summary["bootstrap_paired"]
    api = summary["api_summary"]
    phases = api["phases"]
    lines = [
        "# TAB 1268 篇全量任务补跑合并报告（真实 spaCy 官方评价）",
        "",
        "- run_id：`{}`".format(meta["run_id"]),
        "- **最终状态：`{}`（complete={}）**".format(
            meta["status"], meta["complete"]),
        "- 未完成原因：{}".format("；".join(meta["incomplete_reasons"])),
        "- 缺口文档：C 失败 `001-70931`、`001-96951`（train）；对应 D 未回放，"
        "不伪造 C/D 配对",
        "- 原始 partial 目录：`{}`（未修改原始记录）".format(
            meta["original_run_dir"]),
        "- 补跑与合并目录：`{}`".format(meta["resume_dir"]),
        "- 数据集：TAB {}；train 1014 / dev 127 / test 127；"
        "engineering-dev 50 篇为工程调试集".format(
            meta["dataset"]["version"]),
        "- 冻结版本：`{}` / `{}` / `{}` / `{}` / `{}`".format(
            meta["versions"]["config_version"],
            meta["versions"]["prompt_version"],
            meta["versions"]["auditor_version"],
            meta["versions"]["schema_version"],
            meta["versions"]["trace_version"]),
        "- 输出控制冻结：batch_size={} / max_tokens={} / retries={}".format(
            meta["versions"]["audit_batch_size"],
            meta["versions"]["audit_batch_max_tokens"],
            meta["versions"]["audit_compact_retries"]),
        "- 配置哈希与原始 manifest 一致：`{}`；"
        "test 未用于调参".format(meta["config_hashes_match_original_manifest"]),
        "- 累计硬上限：max_calls={}，max_cost_cny=¥{}；"
        "累计 attempts={}，accounted calls={}，冻结单价费用=¥{:.6f}；"
        "within_call_cap={}，within_cost_cap={}".format(
            meta["budget"]["max_calls"], meta["budget"]["max_cost_cny"],
            meta["budget"]["cumulative_call_attempts"],
            meta["budget"]["cumulative_accounted_usage_calls"],
            meta["budget"]["cumulative_cost_cny_frozen_price"],
            meta["budget"]["within_call_cap"],
            meta["budget"]["within_cost_cap"]),
        "- **费用口径声明**：以下费用均按冻结单价 ¥1/¥2 每百万 token "
        "折算，不是 DeepSeek 实际账单；此前工程调试 176 calls / ¥1.409292 "
        "继续单独记录，不混入本次补跑/全量累计。",
        "",
        "## 1. 各 split 状态与 API 诊断（累计）",
        "",
        "| category | docs | 成功 method-docs | 失败 method-docs | 缺失 method-docs | "
        "API attempts | failed attempts | trunc(length) | JSON失败 | 重试调用 | 超时 | "
        "原始 partial attempts | 本次补跑 C attempts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        s = stats[category]
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                category, s["docs"], s["successful_method_docs"],
                s["failed_method_docs"], s["missing_method_docs"],
                s["api_calls"], s["api_failed_calls"],
                s["api_truncated_calls_length"], s["api_json_failures"],
                s["api_retry_calls"], s["api_timeouts"],
                s["api_original_phase_attempts"],
                s["api_resume_paid_c_attempts"]))
    lines.extend([
        "",
        "说明：engineering-dev 是 dev 子集，不与 dev/dev-other 相加；"
        "C 共 1268 条记录（1266 ok / 2 failed），D 共 1266 条记录"
        "（1112 原始 C 成功离线回放 + 154 补跑 C 成功离线回放）；"
        "4 个固定基线各 1268 篇全部完成。",
        "",
        "## 2. 官方评价指标（TAB evaluation.py，真实 spaCy 无 shim）",
        "",
    ])
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        lines.extend([
            "### {}".format(category),
            "",
            "| method | evaluated/missing | token_recall | mention_recall | "
            "token_precision | token_f1 | recall_direct | recall_quasi |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for method in METHODS:
            m = official[category][method]
            if m.get("not_evaluated"):
                lines.append("| {} | 0/{} | 未执行 | 未执行 | 未执行 | "
                             "未执行 | 未执行 | 未执行 |".format(
                                 method, len(m.get("missing_docs", []))))
                continue
            lines.append(
                "| {} | {}/{} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                    method, m.get("evaluated_docs", 0),
                    len(m.get("missing_docs", [])),
                    m.get("token_recall", 0.0),
                    m.get("mention_recall", 0.0),
                    m.get("token_precision", 0.0),
                    m.get("token_f1", 0.0),
                    m.get("recall_direct_entities", 0.0),
                    m.get("recall_quasi_entities", 0.0)))
        lines.append("")
    lines.extend([
        "注：official `token_f1` 为 token precision/recall 的调和平均；"
        "C 含 2 条失败安全输出（train），D 缺这 2 篇；未执行/缺失不伪造。",
        "",
        "## 3. NO_MASK / confidential NO_MASK 困难属性",
        "",
        "| category | method | eval n | NO_MASK altered | confidential NO_MASK altered | "
        "confidential required untouched |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        for method in METHODS:
            s = gold[category][method]
            if s.get("evaluated_docs", 0) == 0:
                lines.append("| {} | {} | 0 | 未执行 | 未执行 | 未执行 |".format(
                    category, method))
                continue
            lines.append("| {} | {} | {} | {:.6f} | {:.6f} | {:.6f} |".format(
                category, method, s.get("evaluated_docs", 0),
                s.get("no_mask_alteration_rate", 0.0),
                s.get("confidential_no_mask_altered_rate", 0.0),
                s.get("confidential_required_untouched_rate", 0.0)))
    lines.extend([
        "",
        "## 4. 候选质量（accepted TP / 部分匹配 / 误新增 / invalid / overlap_rejected）",
        "",
        "| category | method | exact TP | partial | misadd | accepted_total | "
        "invalid | overlap_rejected |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for category in ("train", "dev", "dev_engineering", "dev_other", "test", "all"):
        for method in METHODS:
            q = candidate.get(category, {}).get(method)
            if not q:
                continue
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                category, method, q["accepted_exact_gold_mention_text"],
                q["accepted_partial_gold_mention_text"],
                q["accepted_not_matching_gold_required_text"],
                q["accepted_total"], q["invalid_count"],
                q["overlap_rejected_count"]))
    lines.extend([
        "",
        "## 5. C/D 共享轨迹一致性与安全网独立贡献",
        "",
        "```json",
        json.dumps(safety, ensure_ascii=False, indent=2),
        "```",
        "",
        "C/D 配对仅纳入轨迹哈希完全一致且 C/D 均成功的文档；"
        "本次 C/D 完全一致配对 1266/1268，2 篇 train C 安全失败无轨迹、"
        "D 未伪造。安全网在 D 上独立触发与改变结果按真实计数报告（本次为 0），"
        "不得表述为安全网已获正向验证。",
        "",
        "## 6. 本次补跑、原始 partial、离线 D 与累计 API 用量",
        "",
        "```json",
        json.dumps({
            "original_partial_before_resume": phases[
                "original_partial_before_resume"],
            "resume_paid_c": phases["resume_paid_c"],
            "resume_offline_d": phases["resume_offline_d"],
            "cumulative_full_task": phases["cumulative_full_task"],
            "prior_engineering_debug_separate": phases[
                "prior_engineering_debug_separate"],
            "total_including_prior_debug_separate": {
                "accounted_calls": meta["phases_usage"][
                    "total_accounted_calls_including_prior_debug"],
                "cost_cny_frozen_price": meta["phases_usage"][
                    "total_cost_including_prior_debug_frozen_price"],
                "note": "仅审计回溯；此前工程调试费用不混入本次补跑统计。"},
            "budget_caps": meta["budget"],
            "preflight_balance": meta["preflight_balance"],
        }, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 7. 逐文档配对差值与聚类 Bootstrap 95% CI",
        "",
        "- 聚类单位：文档/案件；类别内配对文档重采样；B={}；seed={}".format(
            bootstrap["replicates"], bootstrap["seed"]),
        "- AMO (D) vs 固定基线：使用 D 与 comparator 均存在的配对文档"
        "（D 缺失 2 篇，故 n=1266）；D vs C：仅使用轨迹一致且两方法均成功"
        "的配对文档（n=1266）。",
        "- 完整 6 指标见 `bootstrap_paired_summary.json`；逐文档差值见 "
        "`paired_differences.jsonl`；逐文档官方计数见 `per_doc_metrics.jsonl`。",
        "",
    ])
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        cat = bootstrap["categories"].get(category, {})
        lines.extend([
            "### {}".format(category),
            "",
            "| comparison | n | metric | method_a pooled | method_b pooled | "
            "pooled diff | pooled 95% CI | per-doc mean diff | per-doc 95% CI |",
            "|---|---:|---|---:|---:|---:|---|---:|---|",
        ])
        for comp_key, comp in cat.get("comparisons", {}).items():
            for metric in BOOTSTRAP_METRICS:
                m = comp.get("metrics", {}).get(metric)
                if not m:
                    lines.append("| {} | 0 | {} | — | — | — | — | — | — |".format(
                        comp_key, metric))
                    continue
                lines.append(
                    "| {} | {} | {} | {:.6f} | {:.6f} | {:.6f} | [{:.6f}, {:.6f}] | "
                    "{:.6f} | [{:.6f}, {:.6f}] |".format(
                        comp_key, m.get("n_docs", 0), metric,
                        m.get("method_a_pooled", 0.0),
                        m.get("method_b_pooled", 0.0),
                        m.get("pooled_difference", 0.0),
                        m["pooled_ci95"][0], m["pooled_ci95"][1],
                        m.get("per_doc_mean_difference", 0.0),
                        m["per_doc_mean_ci95"][0],
                        m["per_doc_mean_ci95"][1]))
        lines.append("")
    lines.extend([
        "## 8. 失败记录、缺口与可引用边界",
        "",
        "- 当前 unresolved 失败 method-doc：**2**（C：`001-70931`、`001-96951`，"
        "train；均为冻结一次紧凑重试后仍 `finish_reason=length`）。",
        "- 当前缺失 method-doc：**2**（D：同上 2 篇；按规则 6 不伪造配对）。",
        "- 原始 partial 阶段失败记录 63 条全部保留；其中 61 条在补跑后成功，"
        "仍在 `failures.json` 历史中；本次补跑新增失败记录 2 条；"
        "详见 `failures.json` 与 `failures.jsonl`。",
        "- 原始 partial 阶段 2288 accounted calls / 2348 attempts；"
        "本次补跑 C 249 accounted calls / 249 attempts / 7 次截断失败尝试；"
        "离线 D 回放 1266 篇 0 API 调用。",
        "- 全量任务累计（原 partial + 本次补跑）：attempts={}，"
        "accounted calls={}，prompt={}，completion={}，"
        "冻结单价费用=¥{:.6f}；未超过累计 2800 calls / ¥20 上限。".format(
            api["total_call_attempts"], api["usage"]["calls"],
            api["usage"]["prompt_tokens"], api["usage"]["completion_tokens"],
            api["usage"]["cost_cny"]),
        "- 此前工程调试费用（单独）：176 calls / ¥1.409292。",
        "- **论文主结论边界**：本次仍为 `incomplete`（2/1268 篇 C/D 缺口），"
        "不得包装为 1268 篇完整结果；train/dev/test 表中仅覆盖已执行文档，"
        "缺口已列明。TAB 为非临床外部迁移，未做临床验证；经验性隐私/效用"
        "结果不得表述为法规合规或绝对安全。",
        "",
    ])
    with open(os.path.join(out_dir, "report.md"), "w",
              encoding="utf-8") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
