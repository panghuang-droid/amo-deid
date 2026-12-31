"""TAB 1268 篇全量实验运行前预检（不调用任何计费 API）。

检查冻结版本、配置字段、数据划分与工程调试样本隔离、密钥可用性与预算。
若预计最低调用数超过硬上限，按约束立即停止并写出预检报告。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amo_deid import (  # noqa: E402
    CONFIG_VERSION,
    PolicyConfig,
)
from amo_deid.auditor import AuditTraceStore  # noqa: E402
from amo_deid.llm_client import ChatClient  # noqa: E402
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

EXPECTED = {
    "config_version": "amo-deid-config-0.2.3",
    "prompt_version": "audit-prompt-v5-compact-batched",
    "auditor_version": "llm-auditor-v4-compact-batched",
    "schema_version": "audit-schema-v2-compact",
    "trace_version": "audit-trace-v2-batched",
    "type_map_version": "tab-type-map-v1",
    "detector_version": "tab-rule-detector-v1",
}
MAX_CALLS = 2500
MAX_COST_CNY = 20.0
PRICE_IN = 1.0
PRICE_OUT = 2.0
# v2b 实测：83 calls, prompt 211984, completion 103713, cost 0.419410
V2B_ACTUAL = {
    "calls": 83,
    "prompt_tokens": 211984,
    "completion_tokens": 103713,
    "cost_cny": 0.419410,
    "n_docs": 50,
}
RUN_NAME = "tab_full1268_config023_v2b_api"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    checks: List[Dict[str, Any]] = []
    errors: List[str] = []

    def record(name: str, ok: bool, detail: Any) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            errors.append("{}: {}".format(name, detail))

    # 1. 冻结版本
    actual_versions = {
        "config_version": CONFIG_VERSION,
        "prompt_version": PROMPT_VERSION,
        "auditor_version": AUDITOR_VERSION,
        "schema_version": AUDIT_SCHEMA_VERSION,
        "trace_version": AuditTraceStore.version,
        "type_map_version": get_type_mapper().version,
        "detector_version": TAB_RULE_DETECTOR_VERSION,
    }
    version_ok = actual_versions == EXPECTED
    record("frozen_versions", version_ok, {
        "expected": EXPECTED, "actual": actual_versions})

    # 2. 批次与输出控制配置
    config = PolicyConfig()
    config.validate()
    config_ok = (
        config.audit_batch_size == 40
        and config.audit_batch_max_tokens == 4096
        and config.audit_compact_retries == 1)
    record("frozen_output_control", config_ok, {
        "audit_batch_size": config.audit_batch_size,
        "audit_batch_max_tokens": config.audit_batch_max_tokens,
        "audit_compact_retries": config.audit_compact_retries,
        "max_rounds": config.max_rounds,
    })

    # 3. 数据划分与 engineering-dev 标记
    split_counts = {}
    docs_by_split = {}
    all_ids = []
    for split in ("train", "dev", "test"):
        docs = load_tab(
            os.path.join(ROOT, "data", "TAB_repo", "echr_{}.json".format(split)))
        docs_by_split[split] = docs
        split_counts[split] = len(docs)
        all_ids.extend(doc["doc_id"] for doc in docs)
    expected_counts = {"train": 1014, "dev": 127, "test": 127}
    count_ok = split_counts == expected_counts
    unique_ok = len(all_ids) == len(set(all_ids))
    record("official_splits", count_ok and unique_ok, {
        "counts": split_counts, "unique_doc_ids": unique_ok,
        "dataset_version": TAB_VERSION,
    })

    smoke_config_path = os.path.join(
        ROOT, "configs", "tab_smoke50_dev.json")
    with open(smoke_config_path, "r", encoding="utf-8") as handle:
        smoke_config = json.load(handle)
    engineering_ids = [entry["doc_id"] for entry in smoke_config["documents"]]
    engineering_hashes = {
        entry["doc_id"]: entry["text_sha256"]
        for entry in smoke_config["documents"]}
    dev_by_id = {doc["doc_id"]: doc for doc in docs_by_split["dev"]}
    engineering_subset_ok = (
        len(engineering_ids) == 50
        and all(doc_id in dev_by_id for doc_id in engineering_ids)
        and all(dev_by_id[doc_id]["text_sha256"] == engineering_hashes[doc_id]
                for doc_id in engineering_ids))
    record("engineering_dev_isolation", engineering_subset_ok, {
        "n_engineering_dev": len(engineering_ids),
        "all_in_dev_split": all(
            doc_id in dev_by_id for doc_id in engineering_ids),
        "text_hashes_match": all(
            dev_by_id[doc_id]["text_sha256"] == engineering_hashes[doc_id]
            for doc_id in engineering_ids
            if doc_id in dev_by_id),
        "frozen_config_sha256": sha256_file(smoke_config_path),
    })

    # 4. 预算预检：按每批 40 实体计算最低调用数（C 首轮；D 共享轨迹）
    detector = TabRuleDetector()
    batch_stats: Dict[str, Any] = {}
    total_min_calls = 0
    for split in ("train", "dev", "test"):
        doc_batches = []
        det_counts = []
        for doc in docs_by_split[split]:
            n_det = len(detector.detect(doc["text"]))
            det_counts.append(n_det)
            doc_batches.append((n_det + 39) // 40)
        batch_stats[split] = {
            "docs": len(doc_batches),
            "min_calls_batches": sum(doc_batches),
            "mean_batches_per_doc": round(
                sum(doc_batches) / len(doc_batches), 4),
            "max_batches_per_doc": max(doc_batches),
            "mean_rule_detections": round(
                sum(det_counts) / len(det_counts), 3),
            "docs_with_zero_batches": sum(1 for b in doc_batches if b == 0),
        }
        total_min_calls += sum(doc_batches)
    calls_ok = total_min_calls <= MAX_CALLS
    estimated_cost_min = (
        total_min_calls * V2B_ACTUAL["cost_cny"] / V2B_ACTUAL["calls"])
    record("budget_call_cap", calls_ok, {
        "max_calls": MAX_CALLS,
        "minimum_required_calls_round0": total_min_calls,
        "deficit_calls": max(0, total_min_calls - MAX_CALLS),
        "per_split": batch_stats,
        "note": "最低调用数按 C 首轮审计全部实体批次计算；D 共享轨迹不再调用；"
                "尚未计入重试/后续轮次。",
    })
    record("budget_cost_cap_estimate", estimated_cost_min <= MAX_COST_CNY, {
        "max_cost_cny": MAX_COST_CNY,
        "estimated_cost_min_cny_at_v2b_per_call": round(
            estimated_cost_min, 4),
        "v2b_per_call_cost_cny": round(
            V2B_ACTUAL["cost_cny"] / V2B_ACTUAL["calls"], 6),
        "note": "费用按冻结单价 ¥1/¥2 每百万 token 与 v2b 实测每调用均值估算；"
                "费用上限不是本次阻塞项，但调用上限已经不足。",
    })

    # 5. 密钥可用性（仅进程内环境变量；不读取/输出密钥内容）
    client = ChatClient(
        max_calls=MAX_CALLS, max_cost_cny=MAX_COST_CNY,
        price_in=PRICE_IN, price_out=PRICE_OUT, timeout=90)
    key_ok, key_message = client.preflight()
    record("api_key_and_endpoint_preflight", key_ok, {
        "model": client.model,
        "base_url_host": client._base_url,
        "preflight_message": key_message,
        "key_value_read_or_logged": False,
    })

    # 6. 配置/代码哈希
    hash_files = [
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
    config_hashes = {
        rel: sha256_file(os.path.join(ROOT, rel))
        for rel in hash_files
        if os.path.exists(os.path.join(ROOT, rel))}
    record("config_hashes_recorded", len(config_hashes) == len(hash_files), {
        "file_hashes_sha256": config_hashes,
    })

    # 7. 此前工程调试费用（单独记录，不与本次全量混合）
    prior_debug = {
        "v1_smoke50": {
            "run": "runs/20261230T202222_tab_smoke50_dev_api",
            "calls": 60, "prompt_tokens": 255889,
            "completion_tokens": 286953, "cost_cny": 0.829795,
        },
        "v2_aborted_compact_attempt": {
            "run": "runs/20261230T210152_tab_smoke50_dev_api_v2_compact_batched",
            "calls": 33, "prompt_tokens": 86667,
            "completion_tokens": 36710, "cost_cny": 0.160087,
        },
        "v2b_smoke50": {
            "run": "runs/20261230T210440_tab_smoke50_dev_api_v2b_compact_batched",
            "calls": 83, "prompt_tokens": 211984,
            "completion_tokens": 103713, "cost_cny": 0.419410,
        },
    }
    prior_total_calls = sum(v["calls"] for v in prior_debug.values())
    prior_total_cost = sum(v["cost_cny"] for v in prior_debug.values())
    prior_debug["total"] = {
        "calls": prior_total_calls,
        "cost_cny": round(prior_total_cost, 6),
    }

    status = "READY" if not errors else "BLOCKED"
    payload = {
        "status": status,
        "run_name_requested": RUN_NAME,
        "preflight_passed": not errors,
        "errors": errors,
        "checks": checks,
        "budget": {
            "max_calls": MAX_CALLS,
            "max_cost_cny": MAX_COST_CNY,
            "price_in_cny_per_million": PRICE_IN,
            "price_out_cny_per_million": PRICE_OUT,
            "minimum_required_calls_round0": total_min_calls,
            "calls_deficit": max(0, total_min_calls - MAX_CALLS),
            "estimated_cost_min_cny": round(estimated_cost_min, 4),
            "per_split_batches": batch_stats,
        },
        "actual_api_calls_made_by_preflight": 0,
        "prior_engineering_debug_usage": prior_debug,
        "config_hashes": config_hashes,
    }
    out_json = os.path.join(ROOT, "analysis", "tab_full1268_preflight.json")
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    md_lines = [
        "# TAB 1268 篇全量实验预检报告",
        "",
        "- 状态：**{}**".format(status),
        "- 本次预检 API 调用数：**0**（仅密钥/端点可用性预检，不计费）".format(),
        "- 请求 run-name：`{}`".format(RUN_NAME),
        "- 硬上限：calls={}，cost=¥{}（单价 ¥{}/¥{} 每百万 token）".format(
            MAX_CALLS, MAX_COST_CNY, PRICE_IN, PRICE_OUT),
        "- 冻结版本：`{}` / `{}` / `{}` / `{}` / `{}`".format(
            CONFIG_VERSION, PROMPT_VERSION, AUDITOR_VERSION,
            AUDIT_SCHEMA_VERSION, AuditTraceStore.version),
        "- 输出控制：batch_size={}，batch_max_tokens={}，compact_retries={}".format(
            config.audit_batch_size, config.audit_batch_max_tokens,
            config.audit_compact_retries),
        "",
        "## 检查结果",
        "",
    ]
    for item in checks:
        md_lines.append("- [{}] `{}`: `{}`".format(
            "OK" if item["ok"] else "FAIL", item["check"],
            json.dumps(item["detail"], ensure_ascii=False)))
    md_lines.extend([
        "",
        "## 预算结论",
        "",
        "- 最低必需调用数（仅 C 首轮、所有实体按每批 40 个、D 共享轨迹）：**{}**".format(
            total_min_calls),
        "- 硬上限：**{}**；缺口：**{}** 次调用".format(
            MAX_CALLS, max(0, total_min_calls - MAX_CALLS)),
        "- 费用估算：约 **¥{:.4f}**（仍低于 ¥{}；但调用次数上限已不足，"
        "因此按约束立即停止，未发起任何全量 API 调用）".format(
            estimated_cost_min, MAX_COST_CNY),
        "- 各 split 最低批次数：{}".format(json.dumps(
            batch_stats, ensure_ascii=False)),
        "",
        "## 此前工程调试费用（单独记录，不计入本次全量）",
        "",
        "```json",
        json.dumps(prior_debug, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 结论",
        "",
        "预检未通过（调用次数最低需求 2510 > 上限 2500），按用户约束立即停止；",
        "未创建全量结果、未自动扩额。需要用户确认是否提高 max-calls 或调整冻结",
        "批次配置后才能继续。",
        "",
    ])
    out_md = os.path.join(ROOT, "analysis", "tab_full1268_preflight.md")
    with open(out_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines))
    print("status={} min_calls={} max_calls={} deficit={} errors={}".format(
        status, total_min_calls, MAX_CALLS,
        max(0, total_min_calls - MAX_CALLS), errors))
    print("written: {} , {}".format(out_json, out_md))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
