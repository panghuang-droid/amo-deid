"""Offline D replay using shared C audit trace; strictly no API calls."""

from __future__ import annotations

import argparse
import collections
import copy
import datetime
import glob
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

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
from amo_deid.llm_client import LLMError  # noqa: E402
from amo_deid.tab_detector import TAB_RULE_DETECTOR_VERSION  # noqa: E402
from amo_deid.tab_loader import load_tab  # noqa: E402
from tools.run_tab_full_api import (  # noqa: E402
    METHOD_CONFIG_OVERRIDES,
    METHODS,
    SPLIT_ORDER,
    SPLIT_PATHS,
    TRACK,
    candidate_stats_for_record,
    safety_net_action_counts,
    sha256_text,
)
from tools.run_tab_smoke_api import (  # noqa: E402
    gold_mention_stats,
)


def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


class NoApiClient:
    """严禁网络的离线客户端；任何缓存未命中都直接失败。"""

    model = "offline-trace-only"
    context: Dict[str, Any] = {}
    call_log: List[Dict[str, Any]] = []

    def __init__(self) -> None:
        self.attempted_network_calls = 0
        self.last_latency_ms = 0.0
        self.call_log = []
        self.context = {}

    def chat_json(self, messages, temperature=0.0, max_tokens=None):
        self.attempted_network_calls += 1
        raise LLMError("offline replay refused network call")


def load_traces(run_dir: str, resume_dir: Optional[str] = None
                ) -> AuditTraceStore:
    store = AuditTraceStore(path="")
    count = 0
    paths = sorted(glob.glob(os.path.join(
        run_dir, "workers", "worker_*", "audit_trace.jsonl")))
    if resume_dir:
        paths += sorted(glob.glob(os.path.join(
            resume_dir, "paid_c", "workers", "worker_*",
            "audit_trace.jsonl")))
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = store._key(row["doc_id"], int(row["round_index"]),
                                 row.get("batch_index"))
                store._cache[key] = row
                count += 1
    return store, count


def load_frozen_detections(run_dir: str):
    frozen = {}
    for path in sorted(glob.glob(os.path.join(
            run_dir, "workers", "worker_*", "frozen_detections.jsonl"))):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                frozen[row["doc_id"]] = row
    return frozen


def load_target_docs(manifest: dict, target_ids: set):
    entries = {}
    for assignment in manifest["assignments"]:
        for entry in assignment["docs"]:
            if entry["doc_id"] in target_ids:
                entries[entry["doc_id"]] = entry
    docs = {}
    for split in SPLIT_ORDER:
        wanted = [d for d, e in entries.items() if e["split"] == split]
        if not wanted:
            continue
        for doc in load_tab(SPLIT_PATHS[split], doc_ids=wanted):
            docs[doc["doc_id"]] = doc
    return entries, docs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume-dir", required=True)
    parser.add_argument("--phase", default="offline_d_initial")
    parser.add_argument("--doc-ids-file", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    resume_dir = os.path.abspath(args.resume_dir)
    with open(os.path.join(run_dir, "run_manifest.json"), "r",
              encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(os.path.join(resume_dir, "resume_manifest.json"), "r",
              encoding="utf-8") as handle:
        resume_manifest = json.load(handle)
    if args.doc_ids_file:
        with open(args.doc_ids_file, "r", encoding="utf-8") as handle:
            target_ids = set(json.load(handle))
    else:
        target_ids = set(resume_manifest[
            "offline_d_initial_with_valid_trace_doc_ids"])
    if args.limit:
        target_ids = set(sorted(target_ids)[:args.limit])
    entries, docs = load_target_docs(manifest, target_ids)
    frozen = load_frozen_detections(run_dir)
    missing_frozen = sorted(set(target_ids) - set(frozen))
    if missing_frozen:
        raise SystemExit("缺少冻结检测：{}".format(missing_frozen[:5]))
    # 读取 C 成功记录与 trace 校验结果
    c_records = {}
    record_paths = sorted(glob.glob(os.path.join(
        run_dir, "workers", "worker_*", "record_summaries.jsonl")))
    record_paths += sorted(glob.glob(os.path.join(
        resume_dir, "paid_c", "workers", "worker_*",
        "record_summaries.jsonl")))
    for path in record_paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("method") == "amo_deid_no_safety_net":
                    c_records[row["doc_id"]] = row
    trace_store, trace_rows = load_traces(run_dir, resume_dir)
    out_dir = os.path.join(resume_dir, args.phase)
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    engine = DeidEngine(PolicyConfig())
    config = PolicyConfig()
    config.validate()
    client = NoApiClient()
    auditor = LLMAuditor(
        client, prompt_version=resume_manifest["frozen_versions"][
            "prompt_version"], trace_store=trace_store)
    policy = build_policy("amo_deid", auditor=auditor)
    method_config = copy.deepcopy(config)
    for key, value in METHOD_CONFIG_OVERRIDES["amo_deid"].items():
        setattr(method_config, key, value)
    method_config.allow_new_spans = bool(
        TRACK["allow_new_spans"] and policy.uses_audit)
    method_config.allow_fp_correction = bool(
        TRACK["allow_fp_correction"] and policy.uses_audit)
    summary_path = os.path.join(out_dir, "record_summaries.jsonl")
    candidate_path = os.path.join(out_dir, "candidate_quality_details.jsonl")
    failure_path = os.path.join(out_dir, "failures.jsonl")
    public_path = os.path.join(out_dir, "records_public.jsonl")
    counters = collections.Counter()
    trace_problems = []
    start_hashes = {}
    with open(summary_path, "w", encoding="utf-8") as summary_h, \
            open(candidate_path, "w", encoding="utf-8") as cand_h, \
            open(failure_path, "w", encoding="utf-8") as fail_h, \
            open(public_path, "w", encoding="utf-8") as pub_h:
        ordered = sorted(target_ids, key=lambda d: (
            SPLIT_ORDER.index(entries[d]["split"]), d))
        for doc_id in ordered:
            entry = entries[doc_id]
            doc = docs.get(doc_id)
            if doc is None:
                raise SystemExit("缺少文档 {}".format(doc_id))
            if doc["text_sha256"] != entry["text_sha256"]:
                raise SystemExit("文本哈希不一致 {}".format(doc_id))
            frozen_items = frozen[doc_id]["detections"]
            if len(frozen_items) != entry["n_rule_detections"]:
                raise SystemExit("冻结检测数量不一致 {}".format(doc_id))
            detections = [Detection.from_dict(item) for item in frozen_items]
            reused_before = trace_store.reused
            result = engine.run_document(
                doc_id=doc_id, text=doc["text"], detections=detections,
                policy=policy, tier=Tier.L2, policy_name="amo_deid",
                split=entry["split"], seed=int(manifest["seed"]),
                enforce_guardrail=True, config=method_config,
                metadata={"vp_id": doc_id, "template": "tab_full",
                          "split": entry["split"],
                          "engineering_dev": entry["engineering_dev"]})
            apply_versions(result, auditor)
            result.detector_version = TAB_RULE_DETECTOR_VERSION
            result.metrics["api_calls"] = 0
            result.metrics["prompt_tokens"] = 0
            result.metrics["completion_tokens"] = 0
            result.metrics["api_cost_cny"] = 0.0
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
                        "method": "amo_deid",
                        "phase": args.phase}
            cand_row.update(cand_stats)
            cand_h.write(json.dumps(cand_row, ensure_ascii=False) + "\n")
            summary_row = {
                "doc_id": doc_id,
                "split": entry["split"],
                "engineering_dev": entry["engineering_dev"],
                "method": "amo_deid",
                "phase": args.phase,
                "status": result.status,
                "error": result.error,
                "stop_reason": result.metrics.get("stop_reason", ""),
                "masked_original_spans": masked,
                "audit_trace_hashes": result.metrics.get(
                    "audit_trace_hashes", []),
                "safety_net_action_counts": result.metrics[
                    "safety_net_action_counts"],
                "api_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "api_cost_cny": 0.0,
                "audit_batch_count": result.metrics.get(
                    "audit_batch_count", 0),
                "audit_retry_count": result.metrics.get(
                    "audit_retry_count", 0),
                "audit_truncated_responses": result.metrics.get(
                    "audit_truncated_responses", 0),
                "audit_merge_conflicts": result.metrics.get(
                    "audit_merge_conflicts", 0),
            }
            summary_h.write(json.dumps(summary_row, ensure_ascii=False) + "\n")
            counters["processed"] += 1
            counters["ok" if result.status == "ok" else "failed"] += 1
            if result.status != "ok":
                fail_h.write(json.dumps({
                    "doc_id": doc_id, "split": entry["split"],
                    "engineering_dev": entry["engineering_dev"],
                    "method": "amo_deid", "phase": args.phase,
                    "status": result.status,
                    "stop_reason": result.metrics.get("stop_reason", ""),
                    "error": result.error,
                    "api_calls": 0,
                }, ensure_ascii=False) + "\n")
                trace_problems.append({
                    "doc_id": doc_id, "status": result.status,
                    "error": result.error,
                    "stop_reason": result.metrics.get("stop_reason", "")})
            ch = list(c_records.get(doc_id, {}).get(
                "audit_trace_hashes") or [])
            dh = list(result.metrics.get("audit_trace_hashes") or [])
            start_hashes[doc_id] = {"c": ch, "d": dh}
            if ch == dh:
                counters["trace_exact_equal"] += 1
            elif dh and ch[:len(dh)] == dh:
                counters["trace_prefix_equal"] += 1
            else:
                counters["trace_mismatch"] += 1
            if (result.metrics.get("safety_net_action_counts") or {}).get(
                    "total", 0) > 0:
                counters["safety_net_trigger_docs"] += 1
            if counters["processed"] % 100 == 0:
                summary_h.flush()
                cand_h.flush()
                print("offline {} processed {}".format(
                    args.phase, counters["processed"]), flush=True)
    if client.attempted_network_calls != 0:
        raise SystemExit("离线回放尝试联网：{}".format(
            client.attempted_network_calls))
    summary = {
        "phase": args.phase,
        "started_at": now_iso(),
        "elapsed_sec": round(time.time() - started, 2),
        "target_docs": len(target_ids),
        "processed": counters["processed"],
        "ok": counters["ok"],
        "failed": counters["failed"],
        "no_api_policy": True,
        "network_calls_attempted": client.attempted_network_calls,
        "api_calls_recorded": 0,
        "trace_rows_loaded": trace_rows,
        "trace_store_summary": trace_store.summary(),
        "trace_exact_equal_docs": counters["trace_exact_equal"],
        "trace_prefix_equal_docs": counters["trace_prefix_equal"],
        "trace_mismatch_docs": counters["trace_mismatch"],
        "trace_problem_docs": trace_problems,
        "safety_net_trigger_docs": counters["safety_net_trigger_docs"],
        "trace_hash_compare": start_hashes,
        "files": {
            "record_summaries": os.path.relpath(
                summary_path, ROOT).replace("\\", "/"),
            "candidate_quality_details": os.path.relpath(
                candidate_path, ROOT).replace("\\", "/"),
            "failures": os.path.relpath(failure_path, ROOT).replace("\\", "/"),
            "records_public": os.path.relpath(public_path, ROOT).replace(
                "\\", "/"),
        },
    }
    with open(os.path.join(out_dir, "offline_d_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    print(json.dumps({
        "phase": args.phase, "processed": summary["processed"],
        "ok": summary["ok"], "failed": summary["failed"],
        "network_calls_attempted": summary["network_calls_attempted"],
        "trace_exact_equal": summary["trace_exact_equal_docs"],
        "trace_prefix_equal": summary["trace_prefix_equal_docs"],
        "trace_mismatch": summary["trace_mismatch_docs"],
        "safety_net_trigger_docs": summary["safety_net_trigger_docs"],
        "elapsed_sec": summary["elapsed_sec"],
    }, ensure_ascii=False, sort_keys=True))
    return 0 if summary["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
