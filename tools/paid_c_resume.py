"""Paid resume of only missing/failed C docs, cumulative caps preserved."""

from __future__ import annotations

import argparse
import collections
import copy
import datetime
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amo_deid import (  # noqa: E402
    DeidEngine,
    Detection,
    PolicyConfig,
    Tier,
    build_policy,
)
from amo_deid.auditor import (  # noqa: E402
    AuditTraceStore,
    LLMAuditor,
    apply_versions,
)
from amo_deid.llm_client import (  # noqa: E402
    BudgetExceeded,
    ChatClient,
    Usage,
)
from amo_deid.schema import AUDITOR_VERSION, PROMPT_VERSION  # noqa: E402
from amo_deid.tab_detector import TAB_RULE_DETECTOR_VERSION  # noqa: E402
from amo_deid.tab_loader import load_tab  # noqa: E402
from tools.run_tab_full_api import (  # noqa: E402
    CONFIG_VERSION,
    METHOD_CONFIG_OVERRIDES,
    PRICE_IN,
    PRICE_OUT,
    SPLIT_ORDER,
    SPLIT_PATHS,
    TRACK,
    candidate_stats_for_record,
    safety_net_action_counts,
    sha256_text,
    verify_frozen,
)
from tools.verify_tab_resume_state import (  # noqa: E402
    load_record_summaries,
    load_worker_traces,
    validate_doc_trace,
)


def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


class ResumeChatClient(ChatClient):
    def __init__(self, attempts_used: int, attempts_cap: int, **kwargs):
        super().__init__(**kwargs)
        self.attempts_used = int(attempts_used)
        self.attempts_cap = int(attempts_cap)
        self.attempts_blocked = 0

    def chat_json(self, messages, temperature=0.0, max_tokens=None):
        if self.attempts_used >= self.attempts_cap:
            self.attempts_blocked += 1
            raise BudgetExceeded(
                "累计调用尝试达到上限 {}，已停止".format(self.attempts_cap))
        try:
            return super().chat_json(
                messages, temperature=temperature, max_tokens=max_tokens)
        finally:
            self.attempts_used += 1


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def run_worker(worker_index: int, run_dir: str, resume_dir: str) -> None:
    original_manifest = load_json(os.path.join(run_dir, "run_manifest.json"))
    resume_manifest = load_json(os.path.join(
        resume_dir, "resume_manifest.json"))
    verify_frozen()
    remaining = set(resume_manifest["remaining_c_doc_ids"])
    worker_plan = resume_manifest["remaining_worker_allocations"][
        str(worker_index)]
    assignment = original_manifest["assignments"][worker_index]
    doc_entries = [
        entry for entry in assignment["docs"]
        if entry["doc_id"] in remaining]
    if len(doc_entries) != int(worker_plan["resume_docs"]):
        raise SystemExit("worker 剩余文档数与计划不一致")
    worker_dir = os.path.join(
        resume_dir, "paid_c", "workers", "worker_{}".format(worker_index))
    os.makedirs(worker_dir, exist_ok=True)
    started = now_iso()
    docs = {}
    by_split = collections.defaultdict(list)
    for entry in doc_entries:
        by_split[entry["split"]].append(entry["doc_id"])
    for split in SPLIT_ORDER:
        wanted = by_split.get(split, [])
        if not wanted:
            continue
        for doc in load_tab(SPLIT_PATHS[split], doc_ids=wanted):
            docs[doc["doc_id"]] = doc
    frozen = {}
    original_frozen_path = os.path.join(
        run_dir, "workers", "worker_{}".format(worker_index),
        "frozen_detections.jsonl")
    with open(original_frozen_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["doc_id"] in remaining:
                frozen[row["doc_id"]] = row
    for entry in doc_entries:
        doc_id = entry["doc_id"]
        doc = docs.get(doc_id)
        if doc is None:
            raise SystemExit("缺少文档 {}".format(doc_id))
        if doc["text_sha256"] != entry["text_sha256"]:
            raise SystemExit("文本哈希不一致 {}".format(doc_id))
        if doc_id not in frozen:
            raise SystemExit("缺少冻结检测 {}".format(doc_id))
        if len(frozen[doc_id]["detections"]) != entry["n_rule_detections"]:
            raise SystemExit("冻结检测数量不一致 {}".format(doc_id))
        if frozen[doc_id].get("detector_version") != TAB_RULE_DETECTOR_VERSION:
            raise SystemExit("冻结检测器版本不一致 {}".format(doc_id))
    config = PolicyConfig()
    config.validate()
    engine = DeidEngine(config)
    trace_path = os.path.join(worker_dir, "audit_trace.jsonl")
    trace_store = AuditTraceStore(trace_path)
    client = ResumeChatClient(
        attempts_used=int(worker_plan["attempts"]),
        attempts_cap=int(worker_plan["attempts_cap_cumulative"]),
        max_calls=700, max_cost_cny=4.98,
        price_in=PRICE_IN, price_out=PRICE_OUT, timeout=90)
    client.usage = Usage(
        calls=int(worker_plan["accounted_usage_calls"]),
        prompt_tokens=int(worker_plan["prompt_tokens"]),
        completion_tokens=int(worker_plan["completion_tokens"]),
        cost_cny=float(worker_plan["cost_cny"]))
    base_usage = dict(calls=client.usage.calls,
                      prompt_tokens=client.usage.prompt_tokens,
                      completion_tokens=client.usage.completion_tokens,
                      cost_cny=client.usage.cost_cny)
    base_attempts = client.attempts_used
    api_auditor = LLMAuditor(
        client, prompt_version=PROMPT_VERSION, trace_store=trace_store)
    policy = build_policy("amo_deid_no_safety_net", auditor=api_auditor)
    method_config = copy.deepcopy(config)
    for key, value in METHOD_CONFIG_OVERRIDES[
            "amo_deid_no_safety_net"].items():
        setattr(method_config, key, value)
    method_config.allow_new_spans = bool(
        TRACK["allow_new_spans"] and policy.uses_audit)
    method_config.allow_fp_correction = bool(
        TRACK["allow_fp_correction"] and policy.uses_audit)
    summary_h = open(os.path.join(
        worker_dir, "record_summaries.jsonl"), "w", encoding="utf-8")
    cand_h = open(os.path.join(
        worker_dir, "candidate_details.jsonl"), "w", encoding="utf-8")
    fail_h = open(os.path.join(
        worker_dir, "failures.jsonl"), "w", encoding="utf-8")
    api_h = open(os.path.join(
        worker_dir, "api_calls.jsonl"), "w", encoding="utf-8")
    pub_h = open(os.path.join(
        worker_dir, "records_public.jsonl"), "w", encoding="utf-8")
    truncated = False
    truncation_reason = ""
    consecutive_failures = 0
    completed = 0
    ok_count = 0
    failed_count = 0
    try:
        for entry in doc_entries:
            if truncated:
                break
            doc_id = entry["doc_id"]
            doc = docs[doc_id]
            frozen_items = frozen[doc_id]["detections"]
            detections = [Detection.from_dict(item) for item in frozen_items]
            before_calls = client.usage.calls
            before_prompt = client.usage.prompt_tokens
            before_completion = client.usage.completion_tokens
            before_cost = client.usage.cost_cny
            before_log = len(client.call_log)
            before_attempts = client.attempts_used
            result = engine.run_document(
                doc_id=doc_id, text=doc["text"], detections=detections,
                policy=policy, tier=Tier.L2,
                policy_name="amo_deid_no_safety_net",
                split=entry["split"], seed=int(original_manifest["seed"]),
                enforce_guardrail=True, config=method_config,
                metadata={"vp_id": doc_id, "template": "tab_full",
                          "split": entry["split"],
                          "engineering_dev": entry["engineering_dev"]})
            apply_versions(result, api_auditor)
            result.detector_version = TAB_RULE_DETECTOR_VERSION
            new_entries = client.call_log[before_log:]
            for call_entry in new_entries:
                call_entry["method"] = "amo_deid_no_safety_net"
                call_entry["split"] = entry["split"]
                call_entry["doc_id"] = doc_id
                call_entry["engineering_dev"] = entry["engineering_dev"]
                call_entry["phase"] = "resume_paid_c"
                api_h.write(json.dumps(
                    call_entry, ensure_ascii=False) + "\n")
            result.metrics["api_calls"] = (
                client.usage.calls - before_calls)
            result.metrics["api_attempts"] = (
                client.attempts_used - before_attempts)
            result.metrics["prompt_tokens"] = (
                client.usage.prompt_tokens - before_prompt)
            result.metrics["completion_tokens"] = (
                client.usage.completion_tokens - before_completion)
            result.metrics["api_cost_cny"] = round(
                client.usage.cost_cny - before_cost, 6)
            result.metrics["detections_hash"] = sha256_text(
                json.dumps(frozen_items, sort_keys=True, ensure_ascii=False))
            result.metrics["n_chars"] = len(doc["text"])
            result.metrics["n_rule_detections"] = len(detections)
            masked = result.metrics.get("masked_original_spans", [])
            result.metrics["official_masked_spans_count"] = len(masked)
            result.metrics["safety_net_action_counts"] = (
                safety_net_action_counts(result.action_log, method_config))
            public = result.to_public_dict()
            pub_h.write(json.dumps(public, ensure_ascii=False) + "\n")
            cand_stats = candidate_stats_for_record(
                public, doc, frozen_items)
            cand_row = {"doc_id": doc_id, "split": entry["split"],
                        "engineering_dev": entry["engineering_dev"],
                        "method": "amo_deid_no_safety_net",
                        "phase": "resume_paid_c"}
            cand_row.update(cand_stats)
            cand_h.write(json.dumps(cand_row, ensure_ascii=False) + "\n")
            summary_row = {
                "doc_id": doc_id,
                "split": entry["split"],
                "engineering_dev": entry["engineering_dev"],
                "method": "amo_deid_no_safety_net",
                "phase": "resume_paid_c",
                "status": result.status,
                "error": result.error,
                "stop_reason": result.metrics.get("stop_reason", ""),
                "masked_original_spans": masked,
                "audit_trace_hashes": result.metrics.get(
                    "audit_trace_hashes", []),
                "safety_net_action_counts": result.metrics[
                    "safety_net_action_counts"],
                "api_calls": result.metrics["api_calls"],
                "api_attempts": result.metrics["api_attempts"],
                "prompt_tokens": result.metrics["prompt_tokens"],
                "completion_tokens": result.metrics["completion_tokens"],
                "api_cost_cny": result.metrics["api_cost_cny"],
                "audit_batch_count": result.metrics.get(
                    "audit_batch_count", 0),
                "audit_retry_count": result.metrics.get(
                    "audit_retry_count", 0),
                "audit_truncated_responses": result.metrics.get(
                    "audit_truncated_responses", 0),
                "audit_merge_conflicts": result.metrics.get(
                    "audit_merge_conflicts", 0),
            }
            summary_h.write(json.dumps(
                summary_row, ensure_ascii=False) + "\n")
            completed += 1
            if result.status == "ok":
                ok_count += 1
                consecutive_failures = 0
            else:
                failed_count += 1
                failure_record = {
                    "doc_id": doc_id, "split": entry["split"],
                    "engineering_dev": entry["engineering_dev"],
                    "method": "amo_deid_no_safety_net",
                    "phase": "resume_paid_c",
                    "status": result.status,
                    "stop_reason": result.metrics.get("stop_reason", ""),
                    "error": result.error,
                    "api_calls": result.metrics["api_calls"],
                    "api_attempts": result.metrics["api_attempts"],
                }
                fail_h.write(json.dumps(
                    failure_record, ensure_ascii=False) + "\n")
                consecutive_failures += 1
            if completed % 5 == 0:
                summary_h.flush()
                cand_h.flush()
                fail_h.flush()
                api_h.flush()
                pub_h.flush()
            if consecutive_failures >= 15:
                truncated = True
                truncation_reason = "consecutive_failures"
                break
            if result.metrics.get("stop_reason") == "budget_exhausted":
                truncated = True
                truncation_reason = "api_budget_exhausted"
                break
            if completed < len(doc_entries) and client.usage.calls >= 700:
                truncated = True
                truncation_reason = "worker_cumulative_call_cap_reached"
                break
            if completed < len(doc_entries) and client.usage.cost_cny >= 4.98:
                truncated = True
                truncation_reason = "worker_cumulative_cost_cap_reached"
                break
            if completed < len(doc_entries) and \
                    client.attempts_used >= client.attempts_cap:
                truncated = True
                truncation_reason = "worker_cumulative_attempt_cap_reached"
                break
    finally:
        for handle in (summary_h, cand_h, fail_h, api_h, pub_h):
            handle.flush()
            handle.close()
    resume_usage = {
        "calls": client.usage.calls - base_usage["calls"],
        "prompt_tokens": (
            client.usage.prompt_tokens - base_usage["prompt_tokens"]),
        "completion_tokens": (
            client.usage.completion_tokens - base_usage["completion_tokens"]),
        "cost_cny": round(
            client.usage.cost_cny - base_usage["cost_cny"], 6),
        "attempts": client.attempts_used - base_attempts,
    }
    worker_summary = {
        "worker": worker_index,
        "phase": "resume_paid_c",
        "started_at": started,
        "finished_at": now_iso(),
        "assigned_docs": len(doc_entries),
        "completed_records": completed,
        "ok_records": ok_count,
        "failed_records": failed_count,
        "complete": completed == len(doc_entries) and not truncated
        and failed_count == 0,
        "truncated": truncated,
        "truncation_reason": truncation_reason,
        "cap_calls_cumulative": 700,
        "cap_cost_cny_cumulative": 4.98,
        "attempts_cap_cumulative": client.attempts_cap,
        "attempts_blocked": client.attempts_blocked,
        "resume_usage": resume_usage,
        "cumulative_usage": client.usage.as_dict(),
        "cumulative_attempts": client.attempts_used,
        "base_cumulative_usage": base_usage,
        "base_attempts": base_attempts,
        "trace_store": trace_store.summary(),
        "metadata": {
            "config_version": CONFIG_VERSION,
            "prompt_version": PROMPT_VERSION,
            "auditor_version": AUDITOR_VERSION,
        },
    }
    with open(os.path.join(worker_dir, "worker_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(worker_summary, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    print("resume C worker {} done: {}/{} ok={} failed={} truncated={} "
          "cum_calls={} cum_cost={:.6f} cum_attempts={}".format(
              worker_index, completed, len(doc_entries), ok_count,
              failed_count, truncated, client.usage.calls,
              client.usage.cost_cny, client.attempts_used))


def validate_resume_c(run_dir: str, resume_dir: str) -> Dict[str, Any]:
    resume_manifest = load_json(os.path.join(
        resume_dir, "resume_manifest.json"))
    original_manifest = load_json(os.path.join(run_dir, "run_manifest.json"))
    remaining = set(resume_manifest["remaining_c_doc_ids"])
    paid_root = os.path.join(resume_dir, "paid_c")
    records, dup_records = load_record_summaries(paid_root)
    traces, global_issues, trace_dups, trace_file_count = \
        load_worker_traces(paid_root)
    c_records = {}
    for (method, doc_id), row in records.items():
        if method == "amo_deid_no_safety_net":
            c_records[doc_id] = row
    unexpected_docs = sorted(set(c_records) - remaining)
    ok_docs = sorted(
        d for d, row in c_records.items() if row.get("status") == "ok")
    failed_docs = sorted(
        d for d, row in c_records.items() if row.get("status") != "ok")
    missing_remaining = sorted(remaining - set(c_records))
    trace_results = []
    trace_issues = []
    for doc_id in ok_docs:
        result = validate_doc_trace(doc_id, c_records[doc_id], traces)
        trace_results.append(result)
        if not result["trace_complete"]:
            trace_issues.append(result)
    valid_d_docs = sorted(
        r["doc_id"] for r in trace_results if r["trace_complete"])
    worker_summaries = {}
    for index in range(4):
        path = os.path.join(
            paid_root, "workers", "worker_{}".format(index),
            "worker_summary.json")
        if os.path.exists(path):
            worker_summaries[str(index)] = load_json(path)
    original_cumulative = resume_manifest["original_cumulative"]
    cumulative_attempts = sum(
        int(w.get("cumulative_attempts", 0))
        for w in worker_summaries.values())
    cumulative_usage_calls = sum(
        int((w.get("cumulative_usage") or {}).get("calls", 0))
        for w in worker_summaries.values())
    cumulative_prompt = sum(
        int((w.get("cumulative_usage") or {}).get("prompt_tokens", 0))
        for w in worker_summaries.values())
    cumulative_completion = sum(
        int((w.get("cumulative_usage") or {}).get("completion_tokens", 0))
        for w in worker_summaries.values())
    cumulative_cost = round(sum(
        float((w.get("cumulative_usage") or {}).get("cost_cny", 0.0))
        for w in worker_summaries.values()), 6)
    resume_attempts = sum(
        int((w.get("resume_usage") or {}).get("attempts", 0))
        for w in worker_summaries.values())
    resume_usage_calls = sum(
        int((w.get("resume_usage") or {}).get("calls", 0))
        for w in worker_summaries.values())
    resume_prompt = sum(
        int((w.get("resume_usage") or {}).get("prompt_tokens", 0))
        for w in worker_summaries.values())
    resume_completion = sum(
        int((w.get("resume_usage") or {}).get("completion_tokens", 0))
        for w in worker_summaries.values())
    resume_cost = round(sum(
        float((w.get("resume_usage") or {}).get("cost_cny", 0.0))
        for w in worker_summaries.values()), 6)
    # 从 API 日志独立复核拒绝重复请求已成功 C 文档
    api_calls = []
    api_disallowed_docs = set()
    api_failed = 0
    for path in sorted([
            os.path.join(paid_root, "workers",
                         "worker_{}".format(i), "api_calls.jsonl")
            for i in range(4)]):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                api_calls.append(row)
                if row.get("doc_id") not in remaining:
                    api_disallowed_docs.add(row.get("doc_id"))
                if not row.get("ok"):
                    api_failed += 1
    report = {
        "validated_at": now_iso(),
        "remaining_docs_expected": len(remaining),
        "paid_c_records": len(c_records),
        "paid_c_ok": len(ok_docs),
        "paid_c_failed": len(failed_docs),
        "paid_c_missing": len(missing_remaining),
        "missing_remaining_doc_ids": missing_remaining,
        "failed_doc_ids": failed_docs,
        "ok_doc_ids": ok_docs,
        "unexpected_docs_not_in_remaining": unexpected_docs,
        "duplicate_record_keys": dup_records[:20],
        "trace_file_count": trace_file_count,
        "trace_rows_total": sum(
            len(rounds) for rounds in traces.values()),
        "trace_duplicate_keys": trace_dups[:20],
        "trace_global_issues": global_issues[:20],
        "trace_valid_ok_docs": len(valid_d_docs),
        "trace_invalid_ok_doc_ids": [
            r["doc_id"] for r in trace_issues],
        "trace_issue_details": trace_issues[:50],
        "trace_doc_results": trace_results,
        "offline_d_post_doc_ids": valid_d_docs,
        "network_call_guard": {
            "api_attempts_this_resume": resume_attempts,
            "api_attempt_entries": len(api_calls),
            "api_failed_attempts": api_failed,
            "api_disallowed_doc_ids": sorted(
                d for d in api_disallowed_docs if d),
        },
        "resume_usage": {
            "attempts": resume_attempts,
            "accounted_usage_calls": resume_usage_calls,
            "prompt_tokens": resume_prompt,
            "completion_tokens": resume_completion,
            "cost_cny": resume_cost,
        },
        "cumulative_usage_after_resume": {
            "attempts": cumulative_attempts,
            "accounted_usage_calls": cumulative_usage_calls,
            "prompt_tokens": cumulative_prompt,
            "completion_tokens": cumulative_completion,
            "cost_cny": cumulative_cost,
            "max_calls_cap": 2800,
            "max_cost_cny_cap": 20.0,
            "within_call_cap": cumulative_attempts <= 2800
            and cumulative_usage_calls <= 2800,
            "within_cost_cap": cumulative_cost <= 20.0,
            "per_worker_cumulative_caps": {
                k: {
                    "attempts": w.get("cumulative_attempts"),
                    "attempts_cap": w.get("attempts_cap_cumulative"),
                    "accounted_calls_cap": w.get("cap_calls_cumulative"),
                    "cost_cap": w.get("cap_cost_cny_cumulative"),
                    "truncated": w.get("truncated"),
                    "truncation_reason": w.get("truncation_reason"),
                } for k, w in worker_summaries.items()},
        },
        "worker_summaries": worker_summaries,
        "config_hashes": original_manifest.get("config_hashes"),
    }
    report_path = os.path.join(
        resume_dir, "resume_c_trace_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    doc_list_path = os.path.join(
        resume_dir, "offline_d_post_doc_ids.json")
    with open(doc_list_path, "w", encoding="utf-8") as handle:
        json.dump(valid_d_docs, handle, ensure_ascii=False, indent=2)
    print(json.dumps({
        "remaining_expected": report["remaining_docs_expected"],
        "paid_c_ok": report["paid_c_ok"],
        "paid_c_failed": report["paid_c_failed"],
        "paid_c_missing": report["paid_c_missing"],
        "trace_valid_ok": report["trace_valid_ok_docs"],
        "trace_invalid_ok": report["trace_invalid_ok_doc_ids"],
        "resume_usage": report["resume_usage"],
        "cumulative_usage": report["cumulative_usage_after_resume"],
        "api_guard": report["network_call_guard"],
        "report": os.path.relpath(report_path, ROOT).replace("\\", "/"),
    }, ensure_ascii=False, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume-dir", required=True)
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--workers-only", action="store_true")
    args = parser.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    resume_dir = os.path.abspath(args.resume_dir)
    if args.worker is not None:
        run_worker(args.worker, run_dir, resume_dir)
        return 0
    if not args.validate_only:
        preflight = load_json(os.path.join(
            resume_dir, "preflight_balance.json"))
        if not preflight.get("ok"):
            raise SystemExit("账户/端点预检未通过，拒绝调用 API")
        verify_frozen()
        os.makedirs(os.path.join(resume_dir, "paid_c", "workers"),
                    exist_ok=True)
        existing_records = []
        for index in range(4):
            path = os.path.join(
                resume_dir, "paid_c", "workers",
                "worker_{}".format(index), "record_summaries.jsonl")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                existing_records.append(path)
        if existing_records:
            raise SystemExit(
                "检测到已有补跑 C 记录，拒绝重复请求；如需汇总请用 "
                "--validate-only：{}".format(existing_records[:2]))
        procs = []
        for index in range(4):
            worker_dir = os.path.join(
                resume_dir, "paid_c", "workers",
                "worker_{}".format(index))
            os.makedirs(worker_dir, exist_ok=True)
            log_path = os.path.join(worker_dir, "worker.log")
            log_handle = open(log_path, "w", encoding="utf-8")
            process = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__),
                 "--worker", str(index), "--run-dir", run_dir,
                 "--resume-dir", resume_dir],
                stdout=log_handle, stderr=subprocess.STDOUT,
                env=os.environ.copy())
            procs.append((index, process, log_handle))
        for index, process, log_handle in procs:
            code = process.wait()
            log_handle.close()
            print("paid C worker {} exit_code={}".format(index, code))
        if args.workers_only:
            return 0
    validate_resume_c(run_dir, resume_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
