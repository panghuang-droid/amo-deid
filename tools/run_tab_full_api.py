"""TAB 1268 篇全量真实 API 实验运行器（冻结 v2b compact-batched 配置）。

- 冻结版本：config 0.2.3 / prompt v5 / auditor v4 / schema v2 / trace v2；
  batch_size=40，batch_max_tokens=4096，compact_retries=1。
- 资源上限：max-calls=2800，max-cost-cny=20（用户确认仅修正调用上限）。
- 4 个并行 worker 分摊调用/费用硬上限，每个 worker 独立进程与硬上限；
  train 1014 / dev 127 / test 127 全量运行，test 不用于任何调参。
- 50 篇 engineering-dev 显式标注；此前工程调试费用单独记录。
- 任何 worker 触发调用/费用上限即标记 incomplete，保留全部部分结果。
"""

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amo_deid import (  # noqa: E402
    CONFIG_VERSION,
    DeidEngine,
    Detection,
    PolicyConfig,
    RuleAuditor,
    Tier,
    build_policy,
)
from amo_deid.auditor import (  # noqa: E402
    AuditTraceStore,
    LLMAuditor,
    apply_versions,
)
from amo_deid.llm_client import ChatClient  # noqa: E402
from amo_deid.logging_utils import RunLogger, new_run_dir  # noqa: E402
from amo_deid.schema import (  # noqa: E402
    AUDIT_SCHEMA_VERSION,
    AUDITOR_VERSION,
    PROMPT_VERSION,
)
from amo_deid.tab_detector import (  # noqa: E402
    TAB_RULE_DETECTOR_VERSION,
    TabRuleDetector,
)
from amo_deid.tab_loader import (  # noqa: E402
    TAB_VERSION,
    get_type_mapper,
    load_tab,
)
from amo_deid.tab_official_eval import TabOfficialEvaluator  # noqa: E402
from tools.run_tab_smoke_api import (  # noqa: E402
    METHOD_CONFIG_OVERRIDES,
    METHODS,
    TRACK,
    aggregate_gold_mention_stats,
    file_sha256,
    gold_mention_stats,
)

RUN_NAME = "tab_full1268_config023_v2b_api"
MAX_CALLS = 2800
MAX_COST_CNY = 20.0
PRICE_IN = 1.0
PRICE_OUT = 2.0
WORKERS = 4
MIN_REQUIRED_CALLS = 2510
ENGINEERING_DEV_CONFIG = os.path.join(
    ROOT, "configs", "tab_smoke50_dev.json")
DEFAULT_SEED = 20261230
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20261230
PROMPT_VERSION_EXPECTED = "audit-prompt-v5-compact-batched"
AUDITOR_VERSION_EXPECTED = "llm-auditor-v4-compact-batched"
SCHEMA_VERSION_EXPECTED = "audit-schema-v2-compact"
TRACE_VERSION_EXPECTED = "audit-trace-v2-batched"
CONFIG_VERSION_EXPECTED = "amo-deid-config-0.2.3"
TYPE_MAP_EXPECTED = "tab-type-map-v1"
DETECTOR_EXPECTED = "tab-rule-detector-v1"
SPLIT_ORDER = ["train", "dev", "test"]
SPLIT_PATHS = {
    split: os.path.join(ROOT, "data", "TAB_repo", "echr_{}.json".format(split))
    for split in SPLIT_ORDER
}
SPLIT_EXPECTED_COUNTS = {"train": 1014, "dev": 127, "test": 127}


def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def sha256_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hashes() -> Dict[str, str]:
    files = [
        "configs/tab_type_map_v1.json",
        "configs/tab_smoke50_dev.json",
        "amo_deid/config.py",
        "amo_deid/schema.py",
        "amo_deid/auditor.py",
        "amo_deid/llm_client.py",
        "amo_deid/pipeline.py",
        "amo_deid/policy.py",
        "amo_deid/guardrail.py",
        "amo_deid/tab_detector.py",
        "amo_deid/tab_loader.py",
        "amo_deid/tab_official_eval.py",
        "data/TAB_repo/evaluation.py",
    ]
    return {rel: file_sha256(os.path.join(ROOT, rel))
            for rel in files if os.path.exists(os.path.join(ROOT, rel))}


def verify_frozen() -> Dict[str, Any]:
    cfg = PolicyConfig()
    cfg.validate()
    actual = {
        "config_version": CONFIG_VERSION,
        "prompt_version": PROMPT_VERSION,
        "auditor_version": AUDITOR_VERSION,
        "schema_version": AUDIT_SCHEMA_VERSION,
        "trace_version": AuditTraceStore.version,
        "type_map_version": get_type_mapper().version,
        "detector_version": TAB_RULE_DETECTOR_VERSION,
        "audit_batch_size": cfg.audit_batch_size,
        "audit_batch_max_tokens": cfg.audit_batch_max_tokens,
        "audit_compact_retries": cfg.audit_compact_retries,
        "max_calls": MAX_CALLS,
        "max_cost_cny": MAX_COST_CNY,
    }
    expected = {
        "config_version": CONFIG_VERSION_EXPECTED,
        "prompt_version": PROMPT_VERSION_EXPECTED,
        "auditor_version": AUDITOR_VERSION_EXPECTED,
        "schema_version": SCHEMA_VERSION_EXPECTED,
        "trace_version": TRACE_VERSION_EXPECTED,
        "type_map_version": TYPE_MAP_EXPECTED,
        "detector_version": DETECTOR_EXPECTED,
        "audit_batch_size": 40,
        "audit_batch_max_tokens": 4096,
        "audit_compact_retries": 1,
        "max_calls": MAX_CALLS,
        "max_cost_cny": MAX_COST_CNY,
    }
    if actual != expected:
        raise SystemExit("冻结配置不匹配：actual={} expected={}".format(
            actual, expected))
    return {"actual": actual, "expected": expected}


def engineering_dev_set() -> Tuple[List[str], Dict[str, str], str]:
    with open(ENGINEERING_DEV_CONFIG, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    ids = [entry["doc_id"] for entry in payload["documents"]]
    hashes = {entry["doc_id"]: entry["text_sha256"]
              for entry in payload["documents"]}
    return ids, hashes, file_sha256(ENGINEERING_DEV_CONFIG)


def doc_split_maps(docs_by_split: Dict[str, List[Dict[str, Any]]]):
    split_of = {}
    for split in SPLIT_ORDER:
        for doc in docs_by_split[split]:
            split_of[doc["doc_id"]] = split
    return split_of


def candidate_stats_for_record(record: Dict[str, Any],
                               doc: Dict[str, Any],
                               frozen_list: Sequence[Dict[str, Any]]
                               ) -> Dict[str, Any]:
    suggestion_counts: Dict[str, int] = {}
    issue_counts: Dict[str, int] = {}
    new_span_status: Dict[str, int] = {}
    accepted_quality: Dict[str, int] = {}
    text = doc["text"]
    required_mentions = [
        m for m in doc["mentions"]
        if m["identifier_type"] in ("DIRECT", "QUASI")]
    required_spans = [
        (int(m["start_offset"]), int(m["end_offset"]))
        for m in required_mentions]
    doc_id = record["doc_id"]
    for round_rec in record.get("rounds", []):
        for issue in round_rec.get("audit_issues", []) or []:
            category = str(issue.get("category", "unknown"))
            issue_counts[category] = issue_counts.get(category, 0) + 1
        for suggestion in round_rec.get("audit_suggestions", []) or []:
            entity_id = str(suggestion.get("entity_id", ""))
            action = str(suggestion.get("action", ""))
            if entity_id.startswith(doc_id + "_e") and \
                    entity_id.rsplit("_e", 1)[1].isdigit():
                index = int(entity_id.rsplit("_e", 1)[1])
                if index < len(frozen_list):
                    det = frozen_list[index]
                    det_span = (int(det["start"]), int(det["end"]))
                    overlaps_required = any(
                        det_span[0] < m_end and det_span[1] > m_start
                        for m_start, m_end in required_spans)
                else:
                    overlaps_required = False
            elif "_aug" in entity_id:
                cat = ("keep_on_augmented" if action == "keep"
                       else "mask_on_augmented")
                suggestion_counts[cat] = suggestion_counts.get(cat, 0) + 1
                continue
            else:
                suggestion_counts["other_target"] = (
                    suggestion_counts.get("other_target", 0) + 1)
                continue
            if action == "keep":
                cat = ("keep_on_gold_required" if overlaps_required
                       else "keep_on_nonrequired_or_nongold")
            else:
                cat = ("mask_on_gold_required" if overlaps_required
                       else "mask_on_nonrequired_or_nongold")
            suggestion_counts[cat] = suggestion_counts.get(cat, 0) + 1
        for entry in round_rec.get("new_span_log", []) or []:
            status = str(entry.get("status", "unknown"))
            new_span_status[status] = new_span_status.get(status, 0) + 1
            if status == "accepted":
                candidate_text = str(entry.get("text", ""))
                exact = any(
                    candidate_text == text[m["start_offset"]:m["end_offset"]]
                    for m in required_mentions)
                substring = any(
                    candidate_text and (
                        candidate_text in text[m["start_offset"]:m["end_offset"]]
                        or text[m["start_offset"]:m["end_offset"]] in candidate_text)
                    for m in required_mentions)
                if exact:
                    label = "accepted_exact_gold_mention_text"
                elif substring:
                    label = "accepted_partial_gold_mention_text"
                else:
                    label = "accepted_not_matching_gold_required_text"
                accepted_quality[label] = accepted_quality.get(label, 0) + 1
    return {
        "suggestion_target_action_counts": suggestion_counts,
        "issue_category_counts": issue_counts,
        "new_span_status_counts": new_span_status,
        "accepted_new_span_text_quality": accepted_quality,
    }


def safety_net_action_counts(action_log: Sequence[Any],
                             config: PolicyConfig) -> Dict[str, int]:
    counts = {"total": 0, "direct": 0, "quasi": 0, "other": 0}
    for action in action_log:
        reason = str(getattr(action, "reason", ""))
        if not reason.startswith("safety_net:"):
            continue
        counts["total"] += 1
        risk = config.risk_class_of(getattr(action, "entity_type", ""))
        if risk in ("direct", "direct_date"):
            counts["direct"] += 1
        elif risk == "quasi":
            counts["quasi"] += 1
        else:
            counts["other"] += 1
    return counts


def add_counts(target: Dict[str, int], source: Dict[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + int(value)


# ---------------------------------------------------------------------------
# Main: preflight + manifest + worker orchestration
# ---------------------------------------------------------------------------
def run_preflight_and_manifest(seed: int) -> Tuple[str, Dict[str, Any]]:
    frozen = verify_frozen()
    eng_ids, eng_hashes, smoke_sha = engineering_dev_set()
    docs_by_split: Dict[str, List[Dict[str, Any]]] = {}
    split_counts = {}
    all_ids: List[str] = []
    for split in SPLIT_ORDER:
        docs = load_tab(SPLIT_PATHS[split])
        docs_by_split[split] = docs
        split_counts[split] = len(docs)
        all_ids.extend(doc["doc_id"] for doc in docs)
    if split_counts != SPLIT_EXPECTED_COUNTS:
        raise SystemExit("split 文档数不符：{}".format(split_counts))
    if len(all_ids) != len(set(all_ids)):
        raise SystemExit("存在跨 split 重复 doc_id")
    dev_by_id = {doc["doc_id"]: doc for doc in docs_by_split["dev"]}
    if len(eng_ids) != 50 or not all(
            doc_id in dev_by_id and
            dev_by_id[doc_id]["text_sha256"] == eng_hashes[doc_id]
            for doc_id in eng_ids):
        raise SystemExit("engineering-dev 50 篇隔离校验失败")
    eng_set = set(eng_ids)
    # 批次数与预算预检
    detector = TabRuleDetector()
    per_split_batches = {}
    all_doc_meta: List[Dict[str, Any]] = []
    total_min_calls = 0
    for split in SPLIT_ORDER:
        split_batches = 0
        for doc in docs_by_split[split]:
            n_det = len(detector.detect(doc["text"]))
            n_batches = (n_det + 39) // 40
            split_batches += n_batches
            all_doc_meta.append({
                "split": split,
                "doc_id": doc["doc_id"],
                "engineering_dev": doc["doc_id"] in eng_set,
                "text_sha256": doc["text_sha256"],
                "n_rule_detections": n_det,
                "round0_batches": n_batches,
            })
        per_split_batches[split] = split_batches
        total_min_calls += split_batches
    if total_min_calls != MIN_REQUIRED_CALLS:
        raise SystemExit("最低必需调用数变化：{} != {}".format(
            total_min_calls, MIN_REQUIRED_CALLS))
    if total_min_calls > MAX_CALLS:
        raise SystemExit("最低调用数 {} 超过新上限 {}".format(
            total_min_calls, MAX_CALLS))
    reserve_calls = MAX_CALLS - total_min_calls
    cost_est = total_min_calls * 0.419410 / 83
    if cost_est > MAX_COST_CNY:
        raise SystemExit("预计费用 {:.4f} 超过上限 {}".format(
            cost_est, MAX_COST_CNY))
    client = ChatClient(
        max_calls=MAX_CALLS, max_cost_cny=MAX_COST_CNY,
        price_in=PRICE_IN, price_out=PRICE_OUT, timeout=90)
    key_ok, key_msg = client.preflight()
    if not key_ok:
        raise SystemExit("密钥/端点预检失败：{}".format(key_msg))
    preflight = {
        "status": "READY",
        "created_at": now_iso(),
        "run_name_requested": RUN_NAME,
        "versions": frozen,
        "data": {
            "dataset_version": TAB_VERSION,
            "split_counts": split_counts,
            "engineering_dev": {
                "n_docs": 50,
                "split": "dev",
                "engineering_dev_ids": sorted(eng_ids),
                "frozen_config_sha256": smoke_sha,
                "text_hashes_verified": True,
                "note": "engineering-dev 不得包装成独立测试集",
            },
        },
        "budget": {
            "max_calls": MAX_CALLS,
            "max_cost_cny": MAX_COST_CNY,
            "price_in_cny_per_million": PRICE_IN,
            "price_out_cny_per_million": PRICE_OUT,
            "minimum_required_calls_round0": total_min_calls,
            "reserved_calls_over_minimum": reserve_calls,
            "old_max_calls": 2500,
            "old_max_calls_insufficient": True,
            "resource_adjustment_note": (
                "仅将调用硬上限由 2500 修正为 2800；最低必需 2510，预留 "
                "290 次；费用上限 20 不变；不属于方法/提示词/输出配置变更。"),
            "estimated_cost_min_cny": round(cost_est, 4),
            "per_split_round0_batches": per_split_batches,
            "per_worker_caps": {
                "workers": WORKERS,
                "max_calls_per_worker": MAX_CALLS // WORKERS,
                "max_cost_cny_per_worker": round(
                    MAX_COST_CNY / WORKERS - 0.02, 4),
                "note": "每个 worker 费用上限 4.98，合计内部上限 19.92，"
                        "为单次调用边界预留余量，总硬上限仍为 ¥20。",
            },
        },
        "preflight_key": {
            "available": key_ok,
            "message": key_msg,
            "key_value_read_or_logged": False,
        },
        "prior_engineering_debug_usage": prior_engineering_usage(),
        "config_hashes": config_hashes(),
        "actual_api_calls_by_preflight": 0,
    }
    pre_json = os.path.join(
        ROOT, "analysis", "tab_full1268_preflight_2800.json")
    with open(pre_json, "w", encoding="utf-8") as handle:
        json.dump(preflight, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    pre_md = os.path.join(
        ROOT, "analysis", "tab_full1268_preflight_2800.md")
    with open(pre_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join([
            "# TAB 1268 篇全量实验预检记录（更新调用上限为 2800）",
            "",
            "- 状态：**READY**",
            "- 最低必需调用数：**{}**".format(total_min_calls),
            "- 新调用上限：**{}**".format(MAX_CALLS),
            "- 相对最低需求预留：**{} 次调用**".format(reserve_calls),
            "- 原 2500 次上限设置不足，现已仅修正该资源参数；"
            "费用上限 ¥{} 不变。".format(MAX_COST_CNY),
            "- 冻结版本：`{}` / `{}` / `{}` / `{}` / `{}`".format(
                CONFIG_VERSION, PROMPT_VERSION, AUDITOR_VERSION,
                AUDIT_SCHEMA_VERSION, AuditTraceStore.version),
            "- 输出控制：batch_size=40，batch_max_tokens=4096，retries=1",
            "- 数据划分：train 1014 / dev 127 / test 127；engineering-dev 50 周"
            "于 dev 且哈希校验通过。",
            "- 密钥/端点预检：通过（未输出/写入密钥内容）",
            "- 本次预检计费调用：0",
            "- 费用估算（最低调用数、v2b 实测均值）：约 ¥{:.4f}".format(cost_est),
            "",
        ]))
    # 按批次数平衡分配到 4 个 worker
    assignments = [
        {"worker": index, "cap_calls": MAX_CALLS // WORKERS,
         "cap_cost_cny": round(MAX_COST_CNY / WORKERS - 0.02, 4),
         "docs": [], "load": 0}
        for index in range(WORKERS)]
    split_rank = {split: index for index, split in enumerate(SPLIT_ORDER)}
    ordered = sorted(
        all_doc_meta,
        key=lambda item: (-item["round0_batches"],
                          split_rank[item["split"]], item["doc_id"]))
    for item in ordered:
        target = min(assignments,
                     key=lambda a: (a["load"], a["worker"]))
        target["docs"].append(item)
        target["load"] += item["round0_batches"]
    for assignment in assignments:
        assignment["docs"].sort(
            key=lambda item: (split_rank[item["split"]], item["doc_id"]))
    run_dir = new_run_dir(os.path.join(ROOT, "runs"), RUN_NAME)
    run_id = "tab_full_" + datetime.datetime.now().strftime(
        "%Y%m%dT%H%M%S") + "_config023_v2b"
    manifest = {
        "run_id": run_id,
        "run_name": RUN_NAME,
        "run_dir": run_dir,
        "created_at": now_iso(),
        "seed": seed,
        "versions": frozen["actual"],
        "config_hashes": preflight["config_hashes"],
        "budget": preflight["budget"],
        "data": {
            "split_paths": SPLIT_PATHS,
            "split_counts": split_counts,
            "engineering_dev_ids": sorted(eng_ids),
            "engineering_dev_text_hashes": eng_hashes,
        },
        "assignments": assignments,
        "preflight_file": os.path.relpath(pre_json, ROOT).replace("\\", "/"),
        "prior_engineering_debug_usage": preflight[
            "prior_engineering_debug_usage"],
    }
    with open(os.path.join(run_dir, "run_manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    return run_dir, manifest


def prior_engineering_usage() -> Dict[str, Any]:
    details = []
    for path in [
        "runs/20261230T202222_tab_smoke50_dev_api/summary.json",
        "runs/20261230T210440_tab_smoke50_dev_api_v2b_compact_batched/summary.json",
    ]:
        full = os.path.join(ROOT, path)
        if os.path.exists(full):
            with open(full, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
            usage = summary.get("api_summary", {}).get("usage", {})
            details.append({
                "run": path,
                "calls": usage.get("calls", 0),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "cost_cny": usage.get("cost_cny", 0.0),
            })
    aborted = os.path.join(
        ROOT, "runs",
        "20261230T210152_tab_smoke50_dev_api_v2_compact_batched",
        "records.jsonl")
    if os.path.exists(aborted):
        calls = prompt = completion = 0
        cost = 0.0
        with open(aborted, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                metrics = record.get("metrics", {})
                calls += int(metrics.get("api_calls", 0))
                prompt += int(metrics.get("prompt_tokens", 0))
                completion += int(metrics.get("completion_tokens", 0))
                cost += float(metrics.get("api_cost_cny", 0.0))
        details.append({
            "run": "runs/20261230T210152_tab_smoke50_dev_api_v2_compact_batched",
            "calls": calls, "prompt_tokens": prompt,
            "completion_tokens": completion, "cost_cny": round(cost, 6),
        })
    total_calls = sum(d["calls"] for d in details)
    total_cost = round(sum(d["cost_cny"] for d in details), 6)
    return {"breakdown": details, "total_calls": total_calls,
            "total_cost_cny": total_cost,
            "note": "此前工程调试费用，单独记录，不与本次全量混合。"}


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def run_worker(worker_index: int, run_dir: str) -> None:
    with open(os.path.join(run_dir, "run_manifest.json"), "r",
              encoding="utf-8") as handle:
        manifest = json.load(handle)
    verify_frozen()
    assignment = manifest["assignments"][worker_index]
    worker_dir = os.path.join(run_dir, "workers", "worker_{}".format(
        worker_index))
    os.makedirs(worker_dir, exist_ok=True)
    started = now_iso()
    doc_entries = assignment["docs"]
    doc_ids_by_split: Dict[str, List[str]] = collections.defaultdict(list)
    for entry in doc_entries:
        doc_ids_by_split[entry["split"]].append(entry["doc_id"])
    docs: Dict[str, Dict[str, Any]] = {}
    for split in SPLIT_ORDER:
        wanted = doc_ids_by_split.get(split, [])
        if not wanted:
            continue
        loaded = load_tab(SPLIT_PATHS[split], doc_ids=wanted)
        for doc in loaded:
            docs[doc["doc_id"]] = doc
    engineering = set(manifest["data"]["engineering_dev_ids"])
    expected_hashes = manifest["data"]["engineering_dev_text_hashes"]
    for entry in doc_entries:
        doc = docs.get(entry["doc_id"])
        if doc is None:
            raise SystemExit("worker {} 缺少文档 {}".format(
                worker_index, entry["doc_id"]))
        if doc["text_sha256"] != entry["text_sha256"]:
            raise SystemExit("worker {} 文本哈希不一致 {}".format(
                worker_index, entry["doc_id"]))
        if entry["engineering_dev"] and doc["text_sha256"] != \
                expected_hashes[entry["doc_id"]]:
            raise SystemExit("engineering-dev 哈希不一致 {}".format(
                entry["doc_id"]))
    detector = TabRuleDetector()
    frozen_json: Dict[str, List[Dict[str, Any]]] = {}
    frozen_file = os.path.join(worker_dir, "frozen_detections.jsonl")
    with open(frozen_file, "w", encoding="utf-8") as handle:
        for entry in doc_entries:
            doc = docs[entry["doc_id"]]
            detections = detector.detect(doc["text"])
            items = [d.to_dict() for d in detections]
            frozen_json[entry["doc_id"]] = items
            handle.write(json.dumps({
                "doc_id": doc["doc_id"], "split": entry["split"],
                "engineering_dev": entry["engineering_dev"],
                "detector_version": TAB_RULE_DETECTOR_VERSION,
                "detections": items,
            }, ensure_ascii=False) + "\n")
    config = PolicyConfig()
    config.validate()
    engine = DeidEngine(config)
    tier = Tier.L2
    trace_path = os.path.join(worker_dir, "audit_trace.jsonl")
    trace_store = AuditTraceStore(trace_path)
    client = ChatClient(
        max_calls=int(assignment["cap_calls"]),
        max_cost_cny=float(assignment["cap_cost_cny"]),
        price_in=PRICE_IN, price_out=PRICE_OUT, timeout=90)
    ok, message = client.preflight()
    if not ok:
        raise SystemExit("worker {} preflight 失败：{}".format(
            worker_index, message))
    api_auditor = LLMAuditor(
        client, prompt_version=PROMPT_VERSION, trace_store=trace_store)
    rule_auditor = RuleAuditor()
    logger = RunLogger(worker_dir, manifest["run_id"], store_text=False)
    summary_file = open(os.path.join(worker_dir, "record_summaries.jsonl"),
                        "w", encoding="utf-8")
    candidate_file = open(os.path.join(worker_dir, "candidate_details.jsonl"),
                          "w", encoding="utf-8")
    failure_file = open(os.path.join(worker_dir, "failures.jsonl"),
                        "w", encoding="utf-8")
    api_file = open(os.path.join(worker_dir, "api_calls.jsonl"),
                    "w", encoding="utf-8")

    truncated = False
    truncation_reason = ""
    consecutive_failures = 0
    completed = 0
    expected_records = len(doc_entries) * len(METHODS)
    try:
        for method in METHODS:
            if truncated:
                break
            policy = build_policy(
                method, auditor=api_auditor if method in (
                    "amo_deid_no_safety_net", "amo_deid") else rule_auditor)
            for entry in doc_entries:
                if truncated:
                    break
                doc = docs[entry["doc_id"]]
                doc_id = doc["doc_id"]
                method_config = copy.deepcopy(config)
                for key, value in METHOD_CONFIG_OVERRIDES.get(
                        method, {}).items():
                    setattr(method_config, key, value)
                method_config.allow_new_spans = bool(
                    TRACK["allow_new_spans"] and policy.uses_audit)
                method_config.allow_fp_correction = bool(
                    TRACK["allow_fp_correction"] and policy.uses_audit)
                detections = [
                    Detection.from_dict(item) for item in frozen_json[doc_id]]
                before_calls = client.usage.calls
                before_prompt = client.usage.prompt_tokens
                before_completion = client.usage.completion_tokens
                before_cost = client.usage.cost_cny
                before_log = len(client.call_log)
                result = engine.run_document(
                    doc_id=doc_id, text=doc["text"],
                    detections=detections, policy=policy, tier=tier,
                    policy_name=method, split=entry["split"],
                    seed=int(manifest["seed"]), enforce_guardrail=True,
                    config=method_config,
                    metadata={"vp_id": doc_id, "template": "tab_full",
                              "split": entry["split"],
                              "engineering_dev": entry["engineering_dev"]})
                apply_versions(result, api_auditor if method in (
                    "amo_deid_no_safety_net", "amo_deid") else rule_auditor)
                result.detector_version = TAB_RULE_DETECTOR_VERSION
                new_entries = client.call_log[before_log:]
                for call_entry in new_entries:
                    call_entry["method"] = method
                    call_entry["split"] = entry["split"]
                    call_entry["doc_id"] = doc_id
                    call_entry["engineering_dev"] = entry["engineering_dev"]
                    api_file.write(json.dumps(
                        call_entry, ensure_ascii=False) + "\n")
                if new_entries:
                    api_file.flush()
                result.metrics["api_calls"] = (
                    client.usage.calls - before_calls)
                result.metrics["prompt_tokens"] = (
                    client.usage.prompt_tokens - before_prompt)
                result.metrics["completion_tokens"] = (
                    client.usage.completion_tokens - before_completion)
                result.metrics["api_cost_cny"] = round(
                    client.usage.cost_cny - before_cost, 6)
                result.metrics["detections_hash"] = sha256_text(
                    json.dumps(frozen_json[doc_id], sort_keys=True,
                               ensure_ascii=False))
                result.metrics["n_chars"] = len(doc["text"])
                result.metrics["n_rule_detections"] = len(detections)
                masked = result.metrics.get("masked_original_spans", [])
                result.metrics["official_masked_spans_count"] = len(masked)
                result.metrics["safety_net_action_counts"] = (
                    safety_net_action_counts(result.action_log, method_config))
                logger.log(result)
                public = result.to_public_dict()
                candidate_stats = candidate_stats_for_record(
                    public, doc, frozen_json[doc_id])
                candidate_row = {
                    "doc_id": doc_id, "split": entry["split"],
                    "engineering_dev": entry["engineering_dev"],
                    "method": method}
                candidate_row.update(candidate_stats)
                candidate_file.write(json.dumps(
                    candidate_row, ensure_ascii=False) + "\n")
                summary_row = {
                    "doc_id": doc_id,
                    "split": entry["split"],
                    "engineering_dev": entry["engineering_dev"],
                    "method": method,
                    "status": result.status,
                    "error": result.error,
                    "stop_reason": result.metrics.get("stop_reason", ""),
                    "masked_original_spans": masked,
                    "audit_trace_hashes": result.metrics.get(
                        "audit_trace_hashes", []),
                    "safety_net_action_counts": result.metrics[
                        "safety_net_action_counts"],
                    "api_calls": result.metrics["api_calls"],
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
                summary_file.write(json.dumps(
                    summary_row, ensure_ascii=False) + "\n")
                if result.status != "ok":
                    failure_record = {
                        "doc_id": doc_id, "split": entry["split"],
                        "engineering_dev": entry["engineering_dev"],
                        "method": method, "status": result.status,
                        "stop_reason": result.metrics.get(
                            "stop_reason", ""),
                        "error": result.error,
                        "api_calls": result.metrics["api_calls"],
                    }
                    failure_file.write(json.dumps(
                        failure_record, ensure_ascii=False) + "\n")
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                completed += 1
                if completed % 20 == 0:
                    summary_file.flush()
                    candidate_file.flush()
                    failure_file.flush()
                    logger.flush()
                if consecutive_failures >= 15:
                    truncated = True
                    truncation_reason = "consecutive_failures"
                    break
                if result.metrics.get("stop_reason") == "budget_exhausted":
                    truncated = True
                    truncation_reason = "api_budget_exhausted"
                    break
                if completed < expected_records and \
                        client.usage.calls >= int(assignment["cap_calls"]):
                    truncated = True
                    truncation_reason = "worker_call_cap_reached"
                    break
                if completed < expected_records and \
                        client.usage.cost_cny >= float(
                            assignment["cap_cost_cny"]):
                    truncated = True
                    truncation_reason = "worker_cost_cap_reached"
                    break
    finally:
        summary_file.flush()
        candidate_file.flush()
        failure_file.flush()
        api_file.flush()
        summary_file.close()
        candidate_file.close()
        failure_file.close()
        api_file.close()
        logger.close()
    worker_summary = {
        "worker": worker_index,
        "started_at": started,
        "finished_at": now_iso(),
        "assigned_docs": len(doc_entries),
        "expected_records": expected_records,
        "completed_records": completed,
        "complete": completed == expected_records and not truncated,
        "truncated": truncated,
        "truncation_reason": truncation_reason,
        "cap_calls": assignment["cap_calls"],
        "cap_cost_cny": assignment["cap_cost_cny"],
        "usage": client.usage.as_dict(),
        "trace_store": trace_store.summary(),
        "assigned_batches_round0": sum(
            entry["round0_batches"] for entry in doc_entries),
        "metadata": {
            "config_version": CONFIG_VERSION,
            "prompt_version": PROMPT_VERSION,
            "auditor_version": AUDITOR_VERSION,
            "schema_version": AUDIT_SCHEMA_VERSION,
            "trace_version": AuditTraceStore.version,
        },
    }
    with open(os.path.join(worker_dir, "worker_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(worker_summary, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    print("worker {} done: records {}/{} truncated={} calls={} cost={:.4f}".format(
        worker_index, completed, expected_records, truncated,
        client.usage.calls, client.usage.cost_cny))


# ---------------------------------------------------------------------------
# Main: merge, official evaluation, per-doc metrics, bootstrap
# ---------------------------------------------------------------------------
def official_doc_counts(corpus, module, doc_id: str,
                        spans: Sequence[Sequence[int]]) -> Dict[str, float]:
    md = module.MaskedDocument(
        doc_id, [(int(start), int(end)) for start, end in spans])
    gold_doc = corpus.documents[doc_id]
    masked_t, total_t = corpus._get_mask_counts([md], True, True, True)
    masked_m, total_m = corpus._get_mask_counts([md], True, True, False)
    def entity_counts(include_direct: bool, include_quasi: bool):
        entities = gold_doc.get_entities_to_mask(
            include_direct, include_quasi)
        masked = [e for e in entities if gold_doc.is_masked(md, e)]
        return float(len(masked)), float(len(entities))
    ed_num, ed_den = entity_counts(True, False)
    eq_num, eq_den = entity_counts(False, True)
    def precision_counts(token_level: bool):
        system_masks = []
        for start, end in md.masked_spans:
            if token_level:
                system_masks += list(gold_doc.split_by_tokens(start, end))
            else:
                system_masks.append((start, end))
        if not system_masks:
            return 0.0, 0.0
        weighting = module.UniformTokenWeighting()
        weights = weighting.get_weights(gold_doc.text, system_masks)
        nb_annotators = len(set(
            entity.annotator for entity in gold_doc.entities.values()))
        tp = 0.0
        den = 0.0
        for (start, end), weight in zip(system_masks, weights):
            annotators = gold_doc.get_annotators_for_span(start, end)
            tp += len(annotators) * weight
            den += nb_annotators * weight
        return float(tp), float(den)
    pt_num, pt_den = precision_counts(True)
    pm_num, pm_den = precision_counts(False)
    return {
        "tr_num": float(sum(masked_t.values())),
        "tr_den": float(sum(total_t.values())),
        "mr_num": float(sum(masked_m.values())),
        "mr_den": float(sum(total_m.values())),
        "ep_d_num": ed_num, "ep_d_den": ed_den,
        "ep_q_num": eq_num, "ep_q_den": eq_den,
        "tp_num": pt_num, "tp_den": pt_den,
        "mp_num": pm_num, "mp_den": pm_den,
    }


def metrics_from_counts(counts: Dict[str, float]) -> Dict[str, float]:
    def ratio(num_key: str, den_key: str) -> float:
        den = counts.get(den_key, 0.0)
        return float(counts.get(num_key, 0.0) / den) if den else 0.0
    token_recall = ratio("tr_num", "tr_den")
    mention_recall = ratio("mr_num", "mr_den")
    token_precision = ratio("tp_num", "tp_den")
    mention_precision = ratio("mp_num", "mp_den")
    recall_direct = ratio("ep_d_num", "ep_d_den")
    recall_quasi = ratio("ep_q_num", "ep_q_den")
    token_f1 = (2 * token_precision * token_recall /
                (token_precision + token_recall)
                if (token_precision + token_recall) else 0.0)
    return {
        "token_recall": token_recall,
        "mention_recall": mention_recall,
        "token_precision": token_precision,
        "mention_precision": mention_precision,
        "token_f1": token_f1,
        "recall_direct": recall_direct,
        "recall_quasi": recall_quasi,
    }


def pooled_metric_from_records(
        records: Dict[str, Dict[str, float]], metric: str) -> float:
    def sums(keys: Sequence[str]):
        return (sum(records[doc_id].get(keys[0], 0.0) for doc_id in records),
                sum(records[doc_id].get(keys[1], 0.0) for doc_id in records))
    if metric == "token_recall":
        num, den = sums(("tr_num", "tr_den"))
        return num / den if den else 0.0
    if metric == "mention_recall":
        num, den = sums(("mr_num", "mr_den"))
        return num / den if den else 0.0
    if metric == "token_precision":
        num, den = sums(("tp_num", "tp_den"))
        return num / den if den else 0.0
    if metric == "mention_precision":
        num, den = sums(("mp_num", "mp_den"))
        return num / den if den else 0.0
    if metric == "recall_direct":
        num, den = sums(("ep_d_num", "ep_d_den"))
        return num / den if den else 0.0
    if metric == "recall_quasi":
        num, den = sums(("ep_q_num", "ep_q_den"))
        return num / den if den else 0.0
    if metric == "token_f1":
        tr_num, tr_den = sums(("tr_num", "tr_den"))
        tp_num, tp_den = sums(("tp_num", "tp_den"))
        tr = tr_num / tr_den if tr_den else 0.0
        tp = tp_num / tp_den if tp_den else 0.0
        return 2 * tr * tp / (tr + tp) if (tr + tp) else 0.0
    raise KeyError(metric)


BOOTSTRAP_METRICS = [
    "token_recall", "mention_recall", "token_precision",
    "token_f1", "recall_direct", "recall_quasi"]


def bootstrap_analysis(
        categories_docs: Dict[str, List[str]],
        doc_counts: Dict[str, Dict[str, Dict[str, float]]],
        paired_usable_docs: set,
        doc_meta: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    import numpy as np
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    keys_for_metric = {
        "token_recall": ("tr_num", "tr_den"),
        "mention_recall": ("mr_num", "mr_den"),
        "token_precision": ("tp_num", "tp_den"),
        "recall_direct": ("ep_d_num", "ep_d_den"),
        "recall_quasi": ("ep_q_num", "ep_q_den"),
        "token_f1": None,
    }
    all_comparators = [
        ("amo_deid", "fixed_typed_mask"),
        ("amo_deid", "fixed_delete"),
        ("amo_deid", "single_op_pseudonymize"),
        ("amo_deid", "multi_op_no_audit"),
        ("amo_deid", "amo_deid_no_safety_net"),
    ]
    results: Dict[str, Any] = {
        "method": ("document-level cluster bootstrap; each document/case is "
                   "a cluster; paired resampling within category; percentile "
                   "95% CI; frozen config; deterministic seed"),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "categories": {},
    }
    for category, docs in categories_docs.items():
        if not docs:
            results["categories"][category] = {"n_docs": 0}
            continue
        cat_result: Dict[str, Any] = {"n_docs": len(docs), "comparisons": {}}
        for method_a, method_b in all_comparators:
            if method_a not in doc_counts or method_b not in doc_counts:
                continue
            used_docs = [
                doc_id for doc_id in docs
                if doc_id in doc_counts[method_a]
                and doc_id in doc_counts[method_b]]
            if method_b == "amo_deid_no_safety_net":
                used_docs = [doc_id for doc_id in used_docs
                             if doc_id in paired_usable_docs]
            if not used_docs:
                cat_result["comparisons"][
                    "{}_vs_{}".format(method_a, method_b)] = {
                        "n_docs": 0,
                        "note": "no trace-consistent paired docs"}
                continue
            n = len(used_docs)
            # 为每个指标/方法构造计数数组
            arrays: Dict[str, Dict[str, np.ndarray]] = {}
            for method in (method_a, method_b):
                method_arrays = {}
                for count_key in (
                        "tr_num", "tr_den", "mr_num", "mr_den",
                        "tp_num", "tp_den", "ep_d_num", "ep_d_den",
                        "ep_q_num", "ep_q_den"):
                    method_arrays[count_key] = np.array(
                        [doc_counts[method][doc_id].get(count_key, 0.0)
                         for doc_id in used_docs], dtype=float)
                arrays[method] = method_arrays
            comparison = {
                "n_docs": n,
                "pairing": ("trace_consistent_paired"
                            if method_b == "amo_deid_no_safety_net"
                            else "all_docs_paired"),
                "metrics": {},
            }
            # 生成 bootstrap 重采样索引一次
            indices = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
            # 有效样本中 per-doc 指标（分母为 0 时为 0，与官方 get_recall 行为一致）
            for metric in BOOTSTRAP_METRICS:
                def metric_arrays(method: str):
                    arr = arrays[method]
                    if metric == "token_f1":
                        tr = np.divide(
                            arr["tr_num"], arr["tr_den"],
                            out=np.zeros_like(arr["tr_num"]),
                            where=arr["tr_den"] > 0)
                        tp = np.divide(
                            arr["tp_num"], arr["tp_den"],
                            out=np.zeros_like(arr["tp_num"]),
                            where=arr["tp_den"] > 0)
                        denom = tr + tp
                        return np.divide(
                            2 * tr * tp, denom, out=np.zeros_like(denom),
                            where=denom > 0), arr["tr_num"], arr["tr_den"], \
                            arr["tp_num"], arr["tp_den"]
                    num_key, den_key = keys_for_metric[metric]
                    vals = np.divide(
                        arr[num_key], arr[den_key],
                        out=np.zeros_like(arr[num_key]),
                        where=arr[den_key] > 0)
                    return vals, arr[num_key], arr[den_key], None, None
                vals_a, num_a, den_a, num2_a, den2_a = metric_arrays(method_a)
                vals_b, num_b, den_b, num2_b, den2_b = metric_arrays(method_b)
                point_a = pooled_metric_from_records(
                    {doc_id: doc_counts[method_a][doc_id]
                     for doc_id in used_docs}, metric)
                point_b = pooled_metric_from_records(
                    {doc_id: doc_counts[method_b][doc_id]
                     for doc_id in used_docs}, metric)
                delta_obs = point_a - point_b
                per_doc_delta = vals_a - vals_b
                mean_delta_obs = float(np.mean(per_doc_delta))
                boot_pooled = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
                for b_idx in range(BOOTSTRAP_REPLICATES):
                    idx = indices[b_idx]
                    if metric == "token_f1":
                        tr_num_a = num_a[idx].sum()
                        tr_den_a = den_a[idx].sum()
                        tp_num_a = num2_a[idx].sum()
                        tp_den_a = den2_a[idx].sum()
                        tr_num_b = num_b[idx].sum()
                        tr_den_b = den_b[idx].sum()
                        tp_num_b = num2_b[idx].sum()
                        tp_den_b = den2_b[idx].sum()
                        tr_a = tr_num_a / tr_den_a if tr_den_a else 0.0
                        tp_a = tp_num_a / tp_den_a if tp_den_a else 0.0
                        tr_b = tr_num_b / tr_den_b if tr_den_b else 0.0
                        tp_b = tp_num_b / tp_den_b if tp_den_b else 0.0
                        f1_a = (2 * tr_a * tp_a / (tr_a + tp_a)
                                if (tr_a + tp_a) else 0.0)
                        f1_b = (2 * tr_b * tp_b / (tr_b + tp_b)
                                if (tr_b + tp_b) else 0.0)
                        boot_pooled[b_idx] = f1_a - f1_b
                    else:
                        na = num_a[idx].sum()
                        da = den_a[idx].sum()
                        nb = num_b[idx].sum()
                        db = den_b[idx].sum()
                        boot_pooled[b_idx] = (
                            (na / da if da else 0.0) -
                            (nb / db if db else 0.0))
                boot_mean = per_doc_delta[indices].mean(axis=1)
                def ci95(values: np.ndarray):
                    return [float(np.percentile(values, 2.5)),
                            float(np.percentile(values, 97.5))]
                p_two = 2 * min(
                    float(np.mean(boot_pooled <= 0)),
                    float(np.mean(boot_pooled >= 0)))
                p_two = min(1.0, p_two)
                comparison["metrics"][metric] = {
                    "n_docs": n,
                    "method_a": method_a,
                    "method_b": method_b,
                    "method_a_pooled": round(point_a, 6),
                    "method_b_pooled": round(point_b, 6),
                    "pooled_difference": round(delta_obs, 6),
                    "pooled_ci95": [round(v, 6) for v in ci95(boot_pooled)],
                    "pooled_bootstrap_p_two_sided": round(p_two, 6),
                    "per_doc_mean_difference": round(mean_delta_obs, 6),
                    "per_doc_mean_ci95": [
                        round(v, 6) for v in ci95(boot_mean)],
                }
            cat_result["comparisons"][
                "{}_vs_{}".format(method_a, method_b)] = comparison
        results["categories"][category] = cat_result
    return results


def merge_and_evaluate(run_dir: str, manifest: Dict[str, Any]) -> None:
    workers = manifest["budget"]["per_worker_caps"]["workers"]
    worker_summaries = []
    for index in range(workers):
        path = os.path.join(
            run_dir, "workers", "worker_{}".format(index),
            "worker_summary.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                worker_summaries.append(json.load(handle))
    docs_by_split: Dict[str, List[Dict[str, Any]]] = {}
    docs_by_id: Dict[str, Dict[str, Any]] = {}
    for split in SPLIT_ORDER:
        docs = load_tab(SPLIT_PATHS[split])
        docs_by_split[split] = docs
        for doc in docs:
            docs_by_id[doc["doc_id"]] = doc
    eng_ids = set(manifest["data"]["engineering_dev_ids"])
    split_of = {}
    for split in SPLIT_ORDER:
        for doc in docs_by_split[split]:
            split_of[doc["doc_id"]] = split
    # 读取 worker 产物并合并到 run_dir
    per_doc_spans: Dict[str, Dict[str, List[List[int]]]] = {
        method: {} for method in METHODS}
    record_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
    worker_records_lines: Dict[str, List[str]] = {
        "spans": [], "candidate": [], "api": [], "failure": [],
        "trace": []}
    def stream_copy(src: str, dest: str) -> None:
        if not os.path.exists(src):
            return
        with open(src, "r", encoding="utf-8") as src_h, \
                open(dest, "a", encoding="utf-8") as dst_h:
            for line in src_h:
                if line.strip():
                    dst_h.write(line)
    merged_files = {
        "frozen_detections": os.path.join(run_dir, "frozen_detections.jsonl"),
        "record_summaries": os.path.join(
            run_dir, "record_summaries.jsonl"),
        "candidate_details": os.path.join(
            run_dir, "candidate_quality_details.jsonl"),
        "api_calls": os.path.join(run_dir, "api_calls.jsonl"),
        "audit_trace": os.path.join(run_dir, "audit_trace.jsonl"),
        "failure": os.path.join(run_dir, "failures.jsonl"),
    }
    for path in merged_files.values():
        with open(path, "w", encoding="utf-8"):
            pass
    candidate_agg: Dict[str, Dict[str, Dict[str, int]]] = {}
    category_of = {}
    for doc_id, split in split_of.items():
        category_of[doc_id] = "dev_engineering" if (
            split == "dev" and doc_id in eng_ids) else (
            "dev_other" if split == "dev" else split)
    missing_records = []
    for index in range(workers):
        worker_dir = os.path.join(
            run_dir, "workers", "worker_{}".format(index))
        if not os.path.isdir(worker_dir):
            continue
        for key, filename, dest_key in [
            ("spans", "record_summaries.jsonl", "record_summaries"),
            ("candidate", "candidate_details.jsonl", "candidate_details"),
            ("api", "api_calls.jsonl", "api_calls"),
        ]:
            src = os.path.join(worker_dir, filename)
            if os.path.exists(src):
                dest_path = merged_files[dest_key]
                stream_copy(src, dest_path)
        # frozen detections / audit trace
        for key, filename, dest_path in [
            ("frozen_detections", "frozen_detections.jsonl",
             merged_files["frozen_detections"]),
            ("trace", "audit_trace.jsonl", merged_files["audit_trace"]),
        ]:
            src = os.path.join(worker_dir, filename)
            if os.path.exists(src):
                stream_copy(src, dest_path)
        # 读取 record summaries
        with open(os.path.join(worker_dir, "record_summaries.jsonl"),
                  "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                doc_id = row["doc_id"]
                method = row["method"]
                per_doc_spans[method][doc_id] = [
                    [int(a), int(b)]
                    for a, b in row.get("masked_original_spans", [])]
                record_meta[(method, doc_id)] = {
                    key: row.get(key) for key in (
                        "status", "error", "stop_reason",
                        "audit_trace_hashes", "safety_net_action_counts",
                        "api_calls", "prompt_tokens",
                        "completion_tokens", "api_cost_cny",
                        "audit_batch_count", "audit_retry_count",
                        "audit_truncated_responses",
                        "audit_merge_conflicts")}
        with open(os.path.join(worker_dir, "candidate_details.jsonl"),
                  "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                category = category_of.get(
                    row["doc_id"], row.get("split", "unknown"))
                method = row["method"]
                agg = candidate_agg.setdefault(
                    category, {}).setdefault(method, {
                        "suggestion_target_action_counts": {},
                        "issue_category_counts": {},
                        "new_span_status_counts": {},
                        "accepted_new_span_text_quality": {},
                    })
                add_counts(
                    agg["suggestion_target_action_counts"],
                    row.get("suggestion_target_action_counts", {}))
                add_counts(
                    agg["issue_category_counts"],
                    row.get("issue_category_counts", {}))
                add_counts(
                    agg["new_span_status_counts"],
                    row.get("new_span_status_counts", {}))
                add_counts(
                    agg["accepted_new_span_text_quality"],
                    row.get("accepted_new_span_text_quality", {}))
    # 汇总到 all 类别
    all_candidate: Dict[str, Dict[str, int]] = {}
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
    all_docs = list(docs_by_id)
    expected_keys = [(method, doc_id) for method in METHODS
                     for doc_id in all_docs]
    for key in expected_keys:
        if key[1] not in per_doc_spans[key[0]]:
            missing_records.append({"method": key[0], "doc_id": key[1]})
    # 读取 API 调用日志
    api_entries = []
    with open(merged_files["api_calls"], "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                api_entries.append(json.loads(line))
    # 读取 failures（同时合并到 run_dir/failures.jsonl）
    failures = []
    failure_lines = []
    for index in range(workers):
        fpath = os.path.join(
            run_dir, "workers", "worker_{}".format(index), "failures.jsonl")
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        failures.append(json.loads(line))
                        failure_lines.append(line)
    with open(merged_files["failure"], "a", encoding="utf-8") as handle:
        for line in failure_lines:
            handle.write(line)
    # worker 完整性
    worker_complete = (
        len(worker_summaries) == workers
        and all(w.get("complete") for w in worker_summaries))
    complete = worker_complete and not missing_records
    incomplete_reasons = []
    if len(worker_summaries) != workers:
        incomplete_reasons.append("worker summaries missing")
    for summary in worker_summaries:
        if summary.get("truncated"):
            incomplete_reasons.append(
                "worker {}: {}".format(
                    summary["worker"], summary.get("truncation_reason")))
    if missing_records:
        incomplete_reasons.append(
            "missing records: {}".format(len(missing_records)))
    # C/D 轨迹一致性与安全网
    paired_trace_docs = []
    trace_equal_docs = []
    for doc_id in all_docs:
        c_meta = record_meta.get(("amo_deid_no_safety_net", doc_id))
        d_meta = record_meta.get(("amo_deid", doc_id))
        if not c_meta or not d_meta:
            continue
        ch = c_meta.get("audit_trace_hashes") or []
        dh = d_meta.get("audit_trace_hashes") or []
        if ch and dh and ch == dh:
            trace_equal_docs.append(doc_id)
            if c_meta.get("status") == "ok" and d_meta.get("status") == "ok":
                paired_trace_docs.append(doc_id)
    c_record_docs = [d for d in all_docs
                     if ("amo_deid_no_safety_net", d) in record_meta]
    d_record_docs = [d for d in all_docs
                     if ("amo_deid", d) in record_meta]
    c_ok_docs = [d for d in c_record_docs if record_meta[
        ("amo_deid_no_safety_net", d)].get("status") == "ok"]
    d_ok_docs = [d for d in d_record_docs if record_meta[
        ("amo_deid", d)].get("status") == "ok"]
    safety_net = {
        "c_executed_docs": len(c_record_docs),
        "c_successful_docs": len(c_ok_docs),
        "d_executed_docs": len(d_record_docs),
        "d_successful_docs": len(d_ok_docs),
        "docs_with_both_c_and_d": len(
            set(c_record_docs) & set(d_record_docs)),
        "trace_equal_docs": len(trace_equal_docs),
        "trace_consistent_paired_docs": len(paired_trace_docs),
        "paired_doc_ids": sorted(paired_trace_docs),
        "all_docs_with_d_safety_net_trigger": 0,
        "all_docs_d_safety_net_actions": 0,
        "paired_docs_with_d_safety_net_trigger": 0,
        "paired_docs_d_safety_net_actions": 0,
        "paired_docs_result_changed_with_safety_net": 0,
        "paired_docs_result_changed_total": 0,
        "by_split": {},
    }
    paired_set = set(paired_trace_docs)
    for doc_id in all_docs:
        c_meta = record_meta.get(("amo_deid_no_safety_net", doc_id))
        d_meta = record_meta.get(("amo_deid", doc_id))
        if not c_meta or not d_meta:
            continue
        d_sn = (d_meta.get("safety_net_action_counts") or {}).get("total", 0)
        c_sn = (c_meta.get("safety_net_action_counts") or {}).get("total", 0)
        extra = max(0, int(d_sn) - int(c_sn))
        split = split_of[doc_id]
        bucket = safety_net["by_split"].setdefault(split, {
            "docs": 0, "paired_docs": 0,
            "d_safety_net_trigger_docs": 0,
            "d_safety_net_actions": 0,
            "extra_actions": 0,
            "paired_trigger_docs": 0,
            "paired_result_changed_with_safety_net": 0,
            "paired_result_changed_total": 0,
        })
        bucket["docs"] += 1
        if d_sn > 0:
            safety_net["all_docs_with_d_safety_net_trigger"] += 1
            bucket["d_safety_net_trigger_docs"] += 1
        safety_net["all_docs_d_safety_net_actions"] += int(d_sn)
        bucket["d_safety_net_actions"] += int(d_sn)
        bucket["extra_actions"] += extra
        if doc_id in paired_set:
            bucket["paired_docs"] += 1
            spans_c = per_doc_spans["amo_deid_no_safety_net"].get(doc_id, [])
            spans_d = per_doc_spans["amo_deid"].get(doc_id, [])
            changed = spans_c != spans_d
            if d_sn > 0:
                safety_net["paired_docs_with_d_safety_net_trigger"] += 1
                bucket["paired_trigger_docs"] += 1
            safety_net["paired_docs_d_safety_net_actions"] += int(d_sn)
            if changed:
                safety_net["paired_docs_result_changed_total"] += 1
                bucket["paired_result_changed_total"] += 1
                if d_sn > 0:
                    safety_net["paired_docs_result_changed_with_safety_net"] += 1
                    bucket["paired_result_changed_with_safety_net"] += 1
    # 官方评价（真实 spaCy，无 shim）
    categories = {
        "train": [doc["doc_id"] for doc in docs_by_split["train"]],
        "dev": [doc["doc_id"] for doc in docs_by_split["dev"]],
        "dev_engineering": [doc_id for doc_id in
                            [d["doc_id"] for d in docs_by_split["dev"]]
                            if doc_id in eng_ids],
        "dev_other": [doc_id for doc_id in
                      [d["doc_id"] for d in docs_by_split["dev"]]
                      if doc_id not in eng_ids],
        "test": [doc["doc_id"] for doc in docs_by_split["test"]],
    }
    evaluators = {}
    backend_info = {}
    for split in SPLIT_ORDER:
        evaluator = TabOfficialEvaluator(
            SPLIT_PATHS[split],
            doc_ids=[doc["doc_id"] for doc in docs_by_split[split]],
            allow_shims=False)
        if not evaluator.backend.get("uses_real_spacy") or \
                evaluator.backend.get("shims_used"):
            raise SystemExit("官方评价必须真实 spaCy 且无 shim：{}".format(
                evaluator.backend))
        evaluator.backend["spacy_model"] = evaluator.spacy_model
        evaluators[split] = evaluator
        backend_info[split] = dict(evaluator.backend)
    official_raw: Dict[str, Any] = {}
    official_summary: Dict[str, Any] = {}
    for category, doc_ids in categories.items():
        split = category.split("_")[0]
        evaluator = evaluators[split]
        official_raw[category] = {}
        official_summary[category] = {}
        for method in METHODS:
            evaluated_docs = [
                doc_id for doc_id in doc_ids
                if (method, doc_id) in record_meta]
            missing_docs = [
                doc_id for doc_id in doc_ids
                if (method, doc_id) not in record_meta]
            if not evaluated_docs:
                official_raw[category][method] = {
                    "evaluated_doc_ids": [], "missing_doc_ids": missing_docs,
                    "measures": None,
                    "note": "not executed (partial/incomplete run)"}
                official_summary[category][method] = {
                    "not_evaluated": True,
                    "evaluated_docs": 0,
                    "missing_docs": missing_docs,
                }
                continue
            spans_map = {
                doc_id: per_doc_spans[method].get(doc_id, [])
                for doc_id in evaluated_docs}
            outcome = evaluator.evaluate(spans_map)
            measures = dict(outcome["measures"])
            official_raw[category][method] = {
                "evaluated_doc_ids": evaluated_docs,
                "missing_doc_ids": missing_docs,
                "measures": measures,
            }
            official_summary[category][method] = {
                k: v for k, v in measures.items()
                if k != "token_recall_by_type"}
            official_summary[category][method]["evaluated_docs"] = len(
                evaluated_docs)
            official_summary[category][method]["missing_docs"] = missing_docs
    with open(os.path.join(run_dir, "official_evaluation_raw.json"), "w",
              encoding="utf-8") as handle:
        json.dump(official_raw, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    # 补充 mention 级/困难属性指标（partial run: 仅已执行文档）
    gold_stats: Dict[str, Any] = {}
    for category, doc_ids in categories.items():
        gold_stats[category] = {}
        for method in METHODS:
            evaluated_docs = [
                doc_id for doc_id in doc_ids
                if (method, doc_id) in record_meta]
            stats = [gold_mention_stats(
                docs_by_id[doc_id],
                per_doc_spans[method].get(doc_id, []))
                for doc_id in evaluated_docs]
            aggregated = aggregate_gold_mention_stats(stats)
            aggregated["evaluated_docs"] = len(evaluated_docs)
            aggregated["missing_docs"] = len(doc_ids) - len(evaluated_docs)
            gold_stats[category][method] = aggregated
    # 逐文档官方计数与指标（partial run: 仅已执行 method-doc）
    doc_counts: Dict[str, Dict[str, Dict[str, float]]] = {
        method: {} for method in METHODS}
    doc_metric_rows = []
    for split in SPLIT_ORDER:
        evaluator = evaluators[split]
        for doc in docs_by_split[split]:
            doc_id = doc["doc_id"]
            for method in METHODS:
                if (method, doc_id) not in record_meta:
                    continue
                spans = per_doc_spans[method].get(doc_id, [])
                counts = official_doc_counts(
                    evaluator.corpus, evaluator.module, doc_id, spans)
                doc_counts[method][doc_id] = counts
                metrics = metrics_from_counts(counts)
                doc_metric_rows.append({
                    "doc_id": doc_id, "split": split,
                    "engineering_dev": doc_id in eng_ids,
                    "method": method,
                    "metrics": {k: round(v, 6) for k, v in metrics.items()},
                    "counts": counts,
                })
    with open(os.path.join(run_dir, "per_doc_metrics.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in doc_metric_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    # 一致性校验：逐文档汇总 vs 官方 pooled
    sanity = {}
    for category, doc_ids in categories.items():
        sanity[category] = {}
        for method in METHODS:
            evaluated_docs = [
                doc_id for doc_id in doc_ids
                if doc_id in doc_counts[method]]
            if not evaluated_docs:
                continue
            pooled = pooled_metric_from_records(
                {doc_id: doc_counts[method][doc_id]
                 for doc_id in evaluated_docs}, "token_recall")
            sanity[category][method] = {
                "evaluated_docs": len(evaluated_docs),
                "token_recall_from_counts": round(pooled, 6),
                "official_token_recall": official_summary[
                    category][method].get("token_recall"),
            }
    # 逐文档配对差值
    comparators = [
        "fixed_typed_mask", "fixed_delete",
        "single_op_pseudonymize", "multi_op_no_audit",
        "amo_deid_no_safety_net",
    ]
    with open(os.path.join(run_dir, "paired_differences.jsonl"), "w",
              encoding="utf-8") as handle:
        for doc_id in all_docs:
            if doc_id not in doc_counts["amo_deid"]:
                continue
            split = split_of[doc_id]
            d_counts = doc_counts["amo_deid"][doc_id]
            d_metrics = metrics_from_counts(d_counts)
            for comparator in comparators:
                if doc_id not in doc_counts[comparator]:
                    continue
                c_counts = doc_counts[comparator][doc_id]
                c_metrics = metrics_from_counts(c_counts)
                deltas = {
                    metric: round(d_metrics[metric] - c_metrics[metric], 6)
                    for metric in BOOTSTRAP_METRICS}
                handle.write(json.dumps({
                    "doc_id": doc_id, "split": split,
                    "engineering_dev": doc_id in eng_ids,
                    "comparator": comparator,
                    "paired_usable_for_safety_net": doc_id in paired_set,
                    "delta_amo_deid_minus_comparator": deltas,
                }, ensure_ascii=False) + "\n")
    bootstrap = bootstrap_analysis(
        categories, doc_counts, paired_set, {
            doc_id: {"split": split_of[doc_id],
                     "engineering_dev": doc_id in eng_ids}
            for doc_id in all_docs})
    with open(os.path.join(run_dir, "bootstrap_paired_summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(bootstrap, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    # split / category 统计
    def stats_for_category(category: str, doc_ids: List[str]) -> Dict[str, Any]:
        doc_set = set(doc_ids)
        recs = [
            (method, doc_id) for method in METHODS for doc_id in doc_ids
            if (method, doc_id) in record_meta]
        failed = [r for r in recs
                  if record_meta[r].get("status") != "ok"]
        docs_all_ok = sum(
            1 for doc_id in doc_ids
            if all(record_meta.get((m, doc_id), {}).get("status") == "ok"
                   for m in METHODS))
        docs_any_fail = sum(
            1 for doc_id in doc_ids
            if any(record_meta.get((m, doc_id), {}).get("status") != "ok"
                   for m in METHODS))
        calls = [e for e in api_entries
                 if e.get("doc_id") in doc_set]
        by_method = {}
        for method in METHODS:
            method_recs = [r for r in recs if r[0] == method]
            by_method[method] = {
                "records": len(method_recs),
                "success": sum(
                    1 for r in method_recs
                    if record_meta[r].get("status") == "ok"),
                "failed": sum(
                    1 for r in method_recs
                    if record_meta[r].get("status") != "ok"),
                "missing": len(doc_ids) - len(method_recs),
                "calls": sum(
                    int(record_meta[r].get("api_calls") or 0)
                    for r in method_recs),
                "prompt_tokens": sum(
                    int(record_meta[r].get("prompt_tokens") or 0)
                    for r in method_recs),
                "completion_tokens": sum(
                    int(record_meta[r].get("completion_tokens") or 0)
                    for r in method_recs),
                "cost_cny": round(sum(
                    float(record_meta[r].get("api_cost_cny") or 0.0)
                    for r in method_recs), 6),
            }
        return {
            "docs": len(doc_ids),
            "expected_method_docs": len(METHODS) * len(doc_ids),
            "completed_method_docs": len(recs),
            "missing_method_docs": len(METHODS) * len(doc_ids) - len(recs),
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
                1 for e in calls
                if e.get("error_type") in (
                    "output_json_decode", "output_truncated")),
            "api_timeouts": sum(
                1 for e in calls if e.get("error_type") == "timeout"),
            "api_retry_calls": sum(
                1 for e in calls
                if int((e.get("context") or {}).get("attempt", 0)) > 0),
            "audit_batches": sum(
                int(record_meta[r].get("audit_batch_count") or 0)
                for r in recs),
            "audit_retries": sum(
                int(record_meta[r].get("audit_retry_count") or 0)
                for r in recs),
            "audit_truncated_responses": sum(
                int(record_meta[r].get("audit_truncated_responses") or 0)
                for r in recs),
            "by_method": by_method,
        }
    split_stats = {
        category: stats_for_category(category, doc_ids)
        for category, doc_ids in categories.items()}
    # API 总体统计（含本次全量）
    def describe(values: Sequence[float]) -> Dict[str, float]:
        if not values:
            return {"max": 0.0, "mean": 0.0}
        return {"max": round(max(values), 3),
                "mean": round(sum(values) / len(values), 3)}
    error_counts = collections.Counter(
        e.get("error_type") or "unknown" for e in api_entries
        if not e.get("ok"))
    finish_counts = collections.Counter(
        str(e.get("finish_reason") or "") for e in api_entries
        if e.get("finish_reason"))
    total_prompt = sum(int(e.get("prompt_tokens", 0) or 0)
                       for e in api_entries)
    total_completion = sum(int(e.get("completion_tokens", 0) or 0)
                           for e in api_entries)
    total_cost = round(sum(float(e.get("cost_cny", 0.0) or 0.0)
                           for e in api_entries), 6)
    api_summary = {
        "available": True,
        "model": "deepseek-chat",
        "run_scope": "this_full_1268_run_only",
        "total_call_attempts": len(api_entries),
        "total_calls_recorded": len(api_entries),
        "successful_calls": sum(1 for e in api_entries if e.get("ok")),
        "failed_calls": sum(1 for e in api_entries if not e.get("ok")),
        "error_type_counts": dict(error_counts),
        "finish_reason_counts": dict(finish_counts),
        "truncated_completion_count": finish_counts.get("length", 0),
        "timeout_count": error_counts.get("timeout", 0),
        "json_failure_count": error_counts.get(
            "output_json_decode", 0) + error_counts.get(
            "output_truncated", 0),
        "retry_call_attempts": sum(
            1 for e in api_entries
            if int((e.get("context") or {}).get("attempt", 0)) > 0),
        "insufficient_balance_402_count": sum(
            1 for e in api_entries
            if e.get("error_type") == "http_error"
            and e.get("http_status") == 402),
        "usage": {
            "calls": sum(
                int((w.get("usage") or {}).get("calls", 0))
                for w in worker_summaries),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "cost_cny": total_cost,
        },
        "prompt_tokens": describe(
            [e.get("prompt_tokens", 0) for e in api_entries]),
        "completion_tokens": describe(
            [e.get("completion_tokens", 0) for e in api_entries]),
        "request_chars": describe(
            [e.get("request_chars", 0) for e in api_entries]),
        "completion_chars": describe(
            [e.get("completion_chars", 0) for e in api_entries]),
        "latency_ms": describe(
            [e.get("latency_ms", 0.0) for e in api_entries]),
        "max_calls": MAX_CALLS,
        "max_cost_cny": MAX_COST_CNY,
        "within_call_cap": (
            len(api_entries) <= MAX_CALLS
            and sum(int((w.get("usage") or {}).get("calls", 0))
                    for w in worker_summaries) <= MAX_CALLS),
        "within_cost_cap": total_cost <= MAX_COST_CNY,
        "failed_call_details": [
            {k: e.get(k) for k in (
                "call_index", "context", "error_type", "error",
                "http_status", "latency_ms", "finish_reason", "method",
                "split", "doc_id")}
            for e in api_entries if not e.get("ok")],
    }
    usage = api_summary["usage"]
    if api_summary.get("insufficient_balance_402_count", 0) > 0:
        incomplete_reasons.append(
            "provider HTTP 402 Insufficient Balance: {} calls".format(
                api_summary["insufficient_balance_402_count"]))
        complete = False
    # 候选质量按类别整理别名
    candidate_quality = {}
    for category, methods_map in candidate_agg.items():
        candidate_quality[category] = {}
        for method, stats in methods_map.items():
            quality = stats.get("accepted_new_span_text_quality", {})
            statuses = stats.get("new_span_status_counts", {})
            candidate_quality[category][method] = {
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
                "overlap_rejected_count": statuses.get(
                    "overlap_rejected", 0),
                "duplicate_count": statuses.get("duplicate", 0),
            }
    with open(os.path.join(run_dir, "candidate_quality.json"), "w",
              encoding="utf-8") as handle:
        json.dump(candidate_quality, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    with open(os.path.join(run_dir, "failures.json"), "w",
              encoding="utf-8") as handle:
        json.dump(failures, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    failure_reason_counts = collections.Counter()
    for failure in failures:
        error = str(failure.get("error", ""))
        if "Insufficient Balance" in error or "HTTP 402" in error:
            reason = "provider_http_402_insufficient_balance"
        elif "finish_reason=length" in error:
            reason = "output_truncated_length"
        elif "timed out" in error or "timeout" in error.lower():
            reason = "timeout_or_ssl_timeout"
        else:
            reason = failure.get("stop_reason") or "other"
        failure_reason_counts[reason] += 1
    prior = manifest["prior_engineering_debug_usage"]
    run_meta = {
        "run_id": manifest["run_id"],
        "run_name": manifest["run_name"],
        "status": "complete" if complete else "incomplete",
        "complete": complete,
        "incomplete": not complete,
        "incomplete_reasons": incomplete_reasons,
        "started_finished": {
            "manifest_created_at": manifest["created_at"],
            "report_created_at": now_iso(),
        },
        "dataset": {
            "name": "TAB",
            "version": TAB_VERSION,
            "split_counts": SPLIT_EXPECTED_COUNTS,
            "engineering_dev_n": 50,
            "engineering_dev_ids": sorted(eng_ids),
            "note": "engineering-dev 是工程调试集，不包装成独立测试集；"
                    "test 只运行和报告，不用于调参/配置修改。",
        },
        "versions": manifest["versions"],
        "config_hashes": manifest["config_hashes"],
        "budget": {
            **manifest["budget"],
            "actual_this_run": usage,
            "within_limits": (
                usage["calls"] <= MAX_CALLS
                and usage["cost_cny"] <= MAX_COST_CNY),
        },
        "worker_summaries": worker_summaries,
        "official_backend": backend_info,
        "split_stats": split_stats,
        "candidate_quality_file": "candidate_quality.json",
        "failures_file": "failures.json",
        "per_doc_metrics_file": "per_doc_metrics.jsonl",
        "paired_differences_file": "paired_differences.jsonl",
        "bootstrap_file": "bootstrap_paired_summary.json",
        "official_evaluation_raw_file": "official_evaluation_raw.json",
        "failure_reason_counts": dict(failure_reason_counts),
        "prior_engineering_debug_usage": prior,
        "total_session_usage_including_prior": {
            "calls": usage["calls"] + prior["total_calls"],
            "cost_cny": round(
                usage["cost_cny"] + prior["total_cost_cny"], 6),
            "note": "仅供审计回溯；本次全量费用单独在 actual_this_run 中。",
        },
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w",
              encoding="utf-8") as handle:
        json.dump(run_meta, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    summary = {
        "run_meta": run_meta,
        "split_stats": split_stats,
        "official_evaluation": official_summary,
        "official_evaluation_raw_file": "official_evaluation_raw.json",
        "gold_mention_stats": gold_stats,
        "candidate_quality": candidate_quality,
        "safety_net_and_trace": safety_net,
        "bootstrap_paired": bootstrap,
        "api_summary": api_summary,
        "failure_reason_counts": dict(failure_reason_counts),
        "failures": failures,
        "sanity_checks": sanity,
        "limitations": [
            "TAB 仅用于非临床敏感文本外部迁移验证；未使用临床 IE 模型。",
            "engineering-dev 50 篇为工程调试集，不是独立测试集；"
            "test 仅运行和报告，未用于任何调参或配置修改。",
            "本次仅修正调用资源上限为 2800；配置/提示词/schema/批次策略冻结不变。",
            "安全网 C/D 配对结论仅基于轨迹哈希一致且两方法均成功的文档。",
        ],
    }
    with open(os.path.join(run_dir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    write_report(run_dir, summary)
    print("FULL_RUN_STATUS={} calls={} cost={:.6f}".format(
        run_meta["status"], usage["calls"], usage["cost_cny"]))
    print("run_dir={}".format(run_dir))


def write_report(run_dir: str, summary: Dict[str, Any]) -> None:
    meta = summary["run_meta"]
    stats = summary["split_stats"]
    official = summary["official_evaluation"]
    gold = summary["gold_mention_stats"]
    candidate = summary["candidate_quality"]
    safety = summary["safety_net_and_trace"]
    bootstrap = summary["bootstrap_paired"]
    api = summary["api_summary"]
    lines = [
        "# TAB 1268 篇全量真实 API 实验报告",
        "",
        "- run_id：`{}`".format(meta["run_id"]),
        "- 状态：**{}**（本状态与 provider 余额中断同时存在时，不得用于论文主结论）".format(meta["status"]),
        "- 完整性：`complete={}`；原因：{}".format(
            meta["complete"], meta["incomplete_reasons"]),
        "- 数据集：TAB {}；train 1014 / dev 127 / test 127".format(
            meta["dataset"]["version"]),
        "- engineering-dev：50 篇（dev 子集，工程调试集，不包装为独立测试集）",
        "- 版本：`{}` / `{}` / `{}` / `{}` / `{}`".format(
            meta["versions"]["config_version"],
            meta["versions"]["prompt_version"],
            meta["versions"]["auditor_version"],
            meta["versions"]["schema_version"],
            meta["versions"]["trace_version"]),
        "- 输出控制：batch_size={} / max_tokens={} / retries={}".format(
            meta["versions"]["audit_batch_size"],
            meta["versions"]["audit_batch_max_tokens"],
            meta["versions"]["audit_compact_retries"]),
        "- 预算：max_calls={} / max_cost_cny=¥{}（最低必需 2510，预留 290）".format(
            meta["budget"]["max_calls"], meta["budget"]["max_cost_cny"]),
        "- 本次全量实际：call_attempts={}（含失败请求），accounted_usage_calls={}，"
        "successful={}，failed={}；cost=¥{:.6f}（按冻结单价折算，非 provider 账单），"
        "prompt_tokens={}，completion_tokens={}".format(
            api.get("total_call_attempts", api["total_calls_recorded"]),
            api["usage"]["calls"], api["successful_calls"],
            api["failed_calls"], api["usage"]["cost_cny"],
            api["usage"]["prompt_tokens"], api["usage"]["completion_tokens"]),
        "- 此前工程调试费用（单独记录）：calls={}，cost=¥{:.6f}".format(
            meta["prior_engineering_debug_usage"]["total_calls"],
            meta["prior_engineering_debug_usage"]["total_cost_cny"]),
        "- 官方评价后端：真实 spaCy，无 shim（各 split 见 run_meta）",
        "",
        "## 1. 各 split / 类别状态统计",
        "",
        "| category | docs | 成功 method-docs | 失败 method-docs | 缺失 method-docs | "
        "截断(finish=length) | JSON失败 | 重试调用 | 超时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        item = stats[category]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            category, item["docs"], item["successful_method_docs"],
            item["failed_method_docs"], item["missing_method_docs"],
            item["api_truncated_calls_length"], item["api_json_failures"],
            item["api_retry_calls"], item["api_timeouts"]))
    lines.extend([
        "",
        "## 2. 官方评价指标（TAB evaluation.py，真实 spaCy）",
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
                lines.append("| {} | 0/{} | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 |".format(
                    method, len(m.get("missing_docs", []))))
                continue
            lines.append("| {} | {}/{} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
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
        "## 3. NO_MASK / confidential NO_MASK 困难属性",
        "",
        "| category | method | NO_MASK altered | confidential NO_MASK altered | "
        "confidential required untouched |",
        "|---|---|---:|---:|---:|",
    ])
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        for method in METHODS:
            s = gold[category][method]
            if s.get("evaluated_docs", 0) == 0:
                lines.append("| {} | {} | 未执行 | 未执行 | 未执行 |".format(
                    category, method))
                continue
            lines.append("| {} | {} | {:.6f} | {:.6f} | {:.6f} |".format(
                category, method,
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
        "## 5. C/D 共享轨迹与安全网",
        "",
        "```json",
        json.dumps(safety, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 6. 本次全量 API 成本与长度诊断",
        "",
        "```json",
        json.dumps({
            "usage": api["usage"],
            "total_call_attempts": api.get("total_call_attempts"),
            "total_calls_recorded": api["total_calls_recorded"],
            "accounted_usage_calls": api["usage"]["calls"],
            "successful": api["successful_calls"],
            "failed": api["failed_calls"],
            "error_type_counts": api["error_type_counts"],
            "finish_reason_counts": api["finish_reason_counts"],
            "truncated_completion_count": api["truncated_completion_count"],
            "json_failure_count": api["json_failure_count"],
            "timeout_count": api["timeout_count"],
            "insufficient_balance_402_count": api.get(
                "insufficient_balance_402_count", 0),
            "retry_call_attempts": api["retry_call_attempts"],
            "prompt_tokens": api["prompt_tokens"],
            "completion_tokens": api["completion_tokens"],
            "request_chars": api["request_chars"],
            "completion_chars": api["completion_chars"],
            "latency_ms": api["latency_ms"],
            "within_call_cap": api["within_call_cap"],
            "within_cost_cap": api["within_cost_cap"],
        }, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 7. 逐文档配对差值与聚类 Bootstrap 95% CI",
        "",
        "- 聚类单位：文档/案件；按类别内文档配对重采样；B={}；seed={}".format(
            bootstrap["replicates"], bootstrap["seed"]),
        "- 完整 6 指标结果见 `bootstrap_paired_summary.json`；逐文档差值见 "
        "`paired_differences.jsonl`；逐文档指标见 `per_doc_metrics.jsonl`。",
        "- C/D 配对仅使用轨迹一致且两方法均成功的文档。",
        "",
    ])
    for category in ("train", "dev", "dev_engineering", "dev_other", "test"):
        cat = bootstrap["categories"].get(category, {})
        lines.append("### {}".format(category))
        lines.append("")
        lines.append("| comparison | n | metric | pooled diff | 95% CI | "
                     "per-doc mean diff | per-doc 95% CI |")
        lines.append("|---|---:|---|---:|---|---:|---|")
        for comp_key, comp in cat.get("comparisons", {}).items():
            for metric in ("token_recall", "token_f1", "recall_direct",
                           "recall_quasi"):
                m = comp.get("metrics", {}).get(metric)
                if not m:
                    continue
                lines.append("| {} | {} | {} | {:.6f} | [{:.6f}, {:.6f}] | "
                             "{:.6f} | [{:.6f}, {:.6f}] |".format(
                    comp_key, m.get("n_docs", 0), metric,
                    m.get("pooled_difference", 0.0),
                    m["pooled_ci95"][0], m["pooled_ci95"][1],
                    m.get("per_doc_mean_difference", 0.0),
                    m["per_doc_mean_ci95"][0], m["per_doc_mean_ci95"][1]))
        lines.append("")
    lines.extend([
        "## 8. 失败记录与完整性声明",
        "",
        "- 失败 method-doc 数量：{}；按原因：{}；详见 `failures.json`。".format(
            len(summary.get("failures", [])),
            meta.get("failure_reason_counts", {})),
        "- 若为 incomplete：D（AMO 完整方法）可能未执行、C 在部分 split 未完成；"
        "报告中所有指标均只覆盖已执行文档，未执行记录不得解释为全量结果。",
        "- 如果状态为 incomplete，任何表格均只代表部分结果，不得包装为全量结果。",
        "- 不删除失败样本、不只选择成功文档；所有方法共享冻结初始检测；"
        "C/D 共享批次审计轨迹。",
        "",
    ])
    with open(os.path.join(run_dir, "report.md"), "w",
              encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="TAB 1268 全量运行")
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.worker is not None:
        if not args.run_dir:
            raise SystemExit("worker 需要 --run-dir")
        run_worker(args.worker, args.run_dir)
        return
    if args.merge_only:
        if not args.run_dir:
            raise SystemExit("--merge-only 需要 --run-dir")
        manifest_path = os.path.join(args.run_dir, "run_manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        merge_and_evaluate(args.run_dir, manifest)
        return
    run_dir, manifest = run_preflight_and_manifest(args.seed)
    print("PREFLIGHT_OK run_dir={}".format(run_dir))
    sys.stdout.flush()
    procs = []
    for index in range(WORKERS):
        worker_dir = os.path.join(
            run_dir, "workers", "worker_{}".format(index))
        os.makedirs(worker_dir, exist_ok=True)
        log_path = os.path.join(worker_dir, "worker.log")
        log_handle = open(log_path, "w", encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__),
             "--worker", str(index), "--run-dir", run_dir,
             "--seed", str(args.seed)],
            stdout=log_handle, stderr=subprocess.STDOUT,
            env=os.environ.copy())
        procs.append((index, process, log_handle))
    exit_codes = {}
    for index, process, log_handle in procs:
        code = process.wait()
        log_handle.close()
        exit_codes[index] = code
        print("worker_{} exit_code={}".format(index, code))
        sys.stdout.flush()
    merge_and_evaluate(run_dir, manifest)
    print("worker_exit_codes={}".format(exit_codes))


if __name__ == "__main__":
    main()
