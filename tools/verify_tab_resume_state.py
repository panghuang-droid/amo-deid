"""Verify original TAB partial run and build resume manifest (no API calls)."""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amo_deid.auditor import AuditTraceStore  # noqa: E402
from tools.run_tab_full_api import (  # noqa: E402
    DEFAULT_SEED,
    METHODS,
    SPLIT_ORDER,
    config_hashes,
    engineering_dev_set,
    now_iso,
    verify_frozen,
)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_record_summaries(run_dir: str):
    records = {}
    dup = []
    for path in sorted(glob.glob(os.path.join(
            run_dir, "workers", "worker_*", "record_summaries.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["method"], row["doc_id"])
                if key in records:
                    dup.append({"key": list(key), "file": path})
                records[key] = row
    return records, dup


def load_worker_traces(run_dir: str):
    traces = collections.defaultdict(dict)
    issues = []
    duplicates = []
    files = sorted(glob.glob(os.path.join(
        run_dir, "workers", "worker_*", "audit_trace.jsonl")))
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row.get("doc_id"), row.get("round_index"),
                       row.get("batch_index"))
                if key in traces:
                    duplicates.append({"key": list(key),
                                       "file": path, "line": line_no})
                if row.get("trace_version") != AuditTraceStore.version:
                    issues.append({"doc_id": row.get("doc_id"),
                                   "issue": "trace_version_mismatch"})
                traces[row["doc_id"]][
                    (int(row["round_index"]),
                     -1 if row.get("batch_index") is None
                     else int(row["batch_index"]))] = row
    return traces, issues, duplicates, len(files)


def validate_doc_trace(doc_id: str, record: dict, traces: dict):
    rounds = collections.defaultdict(list)
    for (round_index, batch_index), row in traces.get(doc_id, {}).items():
        rounds[round_index].append((batch_index, row))
    trajectory_hashes = []
    round_details = []
    valid = True
    problems = []
    for round_index in sorted(rounds):
        items = sorted(rounds[round_index], key=lambda item: item[0])
        indices = [index for index, _ in items]
        rows = [row for _, row in items]
        hashes = [row.get("trace_hash", "") for row in rows]
        combined = AuditTraceStore.combined_hash(hashes)
        trajectory_hashes.append(combined)
        totals = sorted({row.get("batch_total") for row in rows})
        contiguous = indices == list(range(len(indices)))
        payload_ok = True
        for index, row in items:
            payload = row.get("payload")
            if not isinstance(payload, dict):
                payload_ok = False
                problems.append("payload_not_dict_r{}_b{}".format(
                    round_index, index))
                continue
            if AuditTraceStore.payload_hash(payload) != row.get(
                    "trace_hash"):
                valid = False
                problems.append("payload_hash_mismatch_r{}_b{}".format(
                    round_index, index))
            if payload.get("doc_id") != doc_id:
                payload_ok = False
                problems.append("payload_doc_mismatch_r{}_b{}".format(
                    round_index, index))
            if payload.get("b") != index:
                payload_ok = False
                problems.append("payload_batch_mismatch_r{}_b{}".format(
                    round_index, index))
        if not contiguous or not payload_ok or len(totals) != 1 or \
                totals[0] != len(rows):
            valid = False
            if not contiguous:
                problems.append("noncontiguous_round_{}".format(round_index))
        round_details.append({
            "round_index": round_index,
            "batch_count": len(rows),
            "batch_total_from_payload": totals,
            "combined_hash": combined,
        })
    expected = list(record.get("audit_trace_hashes") or [])
    if not trajectory_hashes:
        valid = False
        problems.append("no_trace_entries")
    if trajectory_hashes != expected:
        valid = False
        problems.append("record_combined_hash_mismatch")
    return {
        "doc_id": doc_id,
        "split": record.get("split"),
        "trace_complete": valid,
        "record_trace_hashes": expected,
        "reconstructed_round_hashes": trajectory_hashes,
        "round_details": round_details,
        "problems": problems,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume-dir", required=True)
    args = parser.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    resume_dir = os.path.abspath(args.resume_dir)
    os.makedirs(resume_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_manifest.json"), "r",
              encoding="utf-8") as handle:
        original_manifest = json.load(handle)
    frozen = verify_frozen()
    current_hashes = config_hashes()
    manifest_hashes = original_manifest.get("config_hashes", {})
    hash_diffs = {}
    for path, old in manifest_hashes.items():
        new = current_hashes.get(path)
        if new != old:
            hash_diffs[path] = {"manifest": old, "current": new}
    versions_match = (
        frozen["actual"]["config_version"] ==
        original_manifest["versions"]["config_version"]
        and frozen["actual"]["prompt_version"] ==
        original_manifest["versions"]["prompt_version"]
        and frozen["actual"]["auditor_version"] ==
        original_manifest["versions"]["auditor_version"]
        and frozen["actual"]["schema_version"] ==
        original_manifest["versions"]["schema_version"]
        and frozen["actual"]["trace_version"] ==
        original_manifest["versions"]["trace_version"]
        and frozen["actual"]["audit_batch_size"] ==
        original_manifest["versions"]["audit_batch_size"]
        and frozen["actual"]["audit_batch_max_tokens"] ==
        original_manifest["versions"]["audit_batch_max_tokens"]
        and frozen["actual"]["audit_compact_retries"] ==
        original_manifest["versions"]["audit_compact_retries"])
    records, duplicate_records = load_record_summaries(run_dir)
    traces, trace_global_issues, trace_dups, trace_file_count = \
        load_worker_traces(run_dir)
    entries = {}
    worker_of = {}
    for worker_index, assignment in enumerate(
            original_manifest["assignments"]):
        for entry in assignment["docs"]:
            entries[entry["doc_id"]] = entry
            worker_of[entry["doc_id"]] = worker_index
    all_docs = list(entries)
    c_ok, c_bad, c_missing = [], [], []
    for doc_id in all_docs:
        row = records.get(("amo_deid_no_safety_net", doc_id))
        if row is None:
            c_missing.append(doc_id)
        elif row.get("status") == "ok":
            c_ok.append(doc_id)
        else:
            c_bad.append(doc_id)
    trace_results = []
    trace_issues = []
    for doc_id in c_ok:
        row = records[("amo_deid_no_safety_net", doc_id)]
        result = validate_doc_trace(doc_id, row, traces)
        trace_results.append(result)
        if not result["trace_complete"]:
            trace_issues.append(result)
    d_ok_initial = [
        doc_id for doc_id in all_docs
        if records.get(("amo_deid", doc_id), {}).get("status") == "ok"]
    # 原始累计用量
    worker_summaries = {}
    worker_usage = {}
    worker_attempts = {}
    for index in range(len(original_manifest["assignments"])):
        worker_dir = os.path.join(
            run_dir, "workers", "worker_{}".format(index))
        with open(os.path.join(worker_dir, "worker_summary.json"), "r",
                  encoding="utf-8") as handle:
            summary = json.load(handle)
        worker_summaries[str(index)] = summary
        worker_usage[str(index)] = dict(summary["usage"])
        attempts = 0
        ok_count = 0
        failed_count = 0
        with open(os.path.join(worker_dir, "api_calls.jsonl"), "r",
                  encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                attempts += 1
                if entry.get("ok"):
                    ok_count += 1
                else:
                    failed_count += 1
        worker_attempts[str(index)] = {
            "attempts": attempts, "ok_calls": ok_count,
            "failed_calls": failed_count,
            "accounted_usage_calls": int(summary["usage"]["calls"]),
            "prompt_tokens": int(summary["usage"]["prompt_tokens"]),
            "completion_tokens": int(
                summary["usage"]["completion_tokens"]),
            "cost_cny": float(summary["usage"]["cost_cny"]),
            "accounted_calls_cap_cumulative": 700,
            "cost_cap_cny_cumulative": 4.98,
        }
    total_attempts = sum(v["attempts"] for v in worker_attempts.values())
    total_usage_calls = sum(
        v["accounted_usage_calls"] for v in worker_attempts.values())
    total_prompt = sum(v["prompt_tokens"] for v in worker_attempts.values())
    total_completion = sum(
        v["completion_tokens"] for v in worker_attempts.values())
    total_cost = round(
        sum(v["cost_cny"] for v in worker_attempts.values()), 6)
    remaining_docs = sorted(c_bad + c_missing)
    per_worker_remaining = {}
    for doc_id in remaining_docs:
        index = worker_of[doc_id]
        per_worker_remaining.setdefault(str(index), []).append(doc_id)
    # 剩余尝试调用在 4 个 worker 间的固定分配，合计严格等于全局剩余额度
    remaining_attempts_global = max(0, 2800 - total_attempts)
    attempt_allocations = {"0": 80, "1": 125, "2": 145, "3": 102}
    if sum(attempt_allocations.values()) != remaining_attempts_global:
        raise SystemExit("剩余调用分配不等于全局剩余额度")
    for index in ("0", "1", "2", "3"):
        docs_i = per_worker_remaining.get(index, [])
        batches = sum(entries[d]["round0_batches"] for d in docs_i)
        info = worker_attempts[index]
        info["resume_docs"] = len(docs_i)
        info["resume_round0_batches"] = batches
        info["attempts_cap_cumulative"] = (
            info["attempts"] + attempt_allocations[index])
        info["resume_attempt_allocation"] = attempt_allocations[index]
        info["resume_accounted_calls_remaining"] = max(
            0, 700 - info["accounted_usage_calls"])
        info["resume_cost_remaining_cny"] = round(
            max(0.0, 4.98 - info["cost_cny"]), 6)
    remaining_batches_total = sum(
        entries[d]["round0_batches"] for d in remaining_docs)
    per_split_remaining = {}
    for split in SPLIT_ORDER:
        docs_s = [d for d in remaining_docs if entries[d]["split"] == split]
        per_split_remaining[split] = {
            "docs": len(docs_s),
            "failed_before": len([d for d in docs_s if d in c_bad]),
            "missing_before": len([d for d in docs_s if d in c_missing]),
            "round0_batches": sum(
                entries[d]["round0_batches"] for d in docs_s),
        }
    preflight_path = os.path.join(resume_dir, "preflight_balance.json")
    preflight = None
    if os.path.exists(preflight_path):
        with open(preflight_path, "r", encoding="utf-8") as handle:
            preflight = json.load(handle)
    report = {
        "checked_at": now_iso(),
        "original_run_dir": os.path.relpath(run_dir, ROOT).replace("\\", "/"),
        "resume_dir": os.path.relpath(resume_dir, ROOT).replace("\\", "/"),
        "config_hashes_match": not hash_diffs,
        "config_hash_diffs": hash_diffs,
        "versions_match": versions_match,
        "frozen_expected": frozen["expected"],
        "frozen_actual": frozen["actual"],
        "trace_file_count": trace_file_count,
        "trace_rows_total": sum(
            len(rounds) for rounds in traces.values()),
        "trace_doc_count": len(traces),
        "trace_duplicate_keys": trace_dups[:20],
        "trace_duplicate_key_count": len(trace_dups),
        "trace_global_issues": trace_global_issues[:20],
        "c_total_attempted": len(c_ok) + len(c_bad),
        "c_ok_docs": len(c_ok),
        "c_failed_docs": len(c_bad),
        "c_missing_docs": len(c_missing),
        "d_ok_docs_before_resume": len(d_ok_initial),
        "trace_valid_for_c_ok_docs": len(trace_results) - len(trace_issues),
        "trace_incomplete_docs": [r["doc_id"] for r in trace_issues],
        "trace_issue_details": trace_issues[:50],
        "trace_doc_results": trace_results,
        "c_ok_doc_ids": sorted(c_ok),
        "c_failed_doc_ids": sorted(c_bad),
        "c_missing_doc_ids": sorted(c_missing),
        "remaining_c_doc_ids": remaining_docs,
        "remaining_c_doc_count": len(remaining_docs),
        "remaining_c_round0_batches": remaining_batches_total,
        "remaining_by_split": per_split_remaining,
        "original_cumulative": {
            "attempts": total_attempts,
            "accounted_usage_calls": total_usage_calls,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "cost_cny": total_cost,
            "worker_breakdown": worker_attempts,
        },
        "cumulative_caps": {
            "max_calls": 2800,
            "max_cost_cny": 20.0,
            "remaining_attempts": remaining_attempts_global,
            "remaining_accounted_calls": max(
                0, 2800 - total_usage_calls),
            "remaining_cost_cny": round(
                max(0.0, 20.0 - total_cost), 6),
            "note": ("沿用原 run 累计计数；max-calls=2800 按全部调用尝试计，"
                     "max-cost-cny=20 按冻结单价折算费用计；"
                     "worker 累计上限仍为 700 accounted calls / ¥4.98。"),
        },
        "preflight_balance_file": os.path.relpath(
            preflight_path, ROOT).replace("\\", "/"),
        "preflight_balance": preflight,
        "offline_d_replay_policy": {
            "initial_c_ok_docs_with_valid_trace": len(trace_results) -
            len(trace_issues),
            "no_api_calls_allowed": True,
            "missing_trace_docs_skipped_and_reported": True,
        },
    }
    trace_path = os.path.join(resume_dir, "trace_integrity_report.json")
    with open(trace_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    resume_manifest = {
        "created_at": now_iso(),
        "run_name": original_manifest.get("run_name"),
        "original_run_id": original_manifest.get("run_id"),
        "original_run_dir": os.path.relpath(run_dir, ROOT).replace("\\", "/"),
        "resume_dir": os.path.relpath(resume_dir, ROOT).replace("\\", "/"),
        "seed": original_manifest.get("seed", DEFAULT_SEED),
        "versions": original_manifest.get("versions"),
        "config_hashes": manifest_hashes,
        "data": original_manifest.get("data"),
        "original_manifest_file": os.path.join(run_dir, "run_manifest.json"),
        "preflight_balance": preflight,
        "trace_integrity_report_file": os.path.relpath(
            trace_path, ROOT).replace("\\", "/"),
        "original_cumulative": report["original_cumulative"],
        "cumulative_caps": report["cumulative_caps"],
        "remaining_c_doc_ids": remaining_docs,
        "remaining_c_by_split": per_split_remaining,
        "remaining_worker_allocations": worker_attempts,
        "offline_d_initial_doc_ids": sorted(c_ok),
        "offline_d_initial_with_valid_trace_doc_ids": [
            r["doc_id"] for r in trace_results
            if r["trace_complete"]],
        "offline_d_trace_issue_doc_ids": [
            r["doc_id"] for r in trace_issues],
        "prior_engineering_debug_usage": original_manifest.get(
            "prior_engineering_debug_usage"),
        "frozen_versions": frozen["expected"],
    }
    manifest_path = os.path.join(resume_dir, "resume_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(resume_manifest, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    print(json.dumps({
        "config_hashes_match": not hash_diffs,
        "versions_match": versions_match,
        "c_ok": len(c_ok),
        "c_failed": len(c_bad),
        "c_missing": len(c_missing),
        "trace_valid": report["trace_valid_for_c_ok_docs"],
        "trace_issues": report["trace_incomplete_docs"],
        "d_ok_before": len(d_ok_initial),
        "remaining_c": len(remaining_docs),
        "remaining_batches": remaining_batches_total,
        "remaining_by_split": per_split_remaining,
        "original_cumulative": {
            "attempts": total_attempts,
            "accounted_calls": total_usage_calls,
            "cost_cny": total_cost,
        },
        "worker_resume_plan": {
            k: {kk: v[kk] for kk in (
                "resume_docs", "resume_round0_batches",
                "attempts_cap_cumulative",
                "resume_attempt_allocation",
                "resume_accounted_calls_remaining",
                "resume_cost_remaining_cny")}
            for k, v in worker_attempts.items()},
        "output": os.path.relpath(manifest_path, ROOT).replace("\\", "/"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if (not hash_diffs and versions_match) else 1


if __name__ == "__main__":
    raise SystemExit(main())
