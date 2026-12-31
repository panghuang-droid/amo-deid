"""TAB 50 篇 dev 工程冒烟运行器（真实 API，预算硬上限 150 次 / ¥2.00）。

- 只读取 configs/tab_smoke50_dev.json 冻结的 50 篇 dev 文档；不触碰 test。
- 固定 tab_type_map_v1、TAB 逐 mention 的 DIRECT/QUASI/NO_MASK 标注与官方
  evaluation.py 评价口径；不使用临床 IE 模型。
- 所有方法共享同一份冻结规则检测 A 输出；C（amo_deid_no_safety_net）与
  D（amo_deid）共享同一份审计轨迹（AuditTraceStore）。
- 失败样本（JSON 解析错误、超时、截断、预算上限）完整保留，不删除重选。
- 本脚本只做工程冒烟；结束后不自动启动 1268 篇全量。
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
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
    resolve_versions,
)
from amo_deid.llm_client import ChatClient  # noqa: E402
from amo_deid.logging_utils import RunLogger, new_run_dir  # noqa: E402
from amo_deid.schema import (  # noqa: E402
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

DEFAULT_CONFIG = os.path.join(ROOT, "configs", "tab_smoke50_dev.json")
DEV_PATH = os.path.join(ROOT, "data", "TAB_repo", "echr_dev.json")
ESTIMATE_PATH = os.path.join(
    ROOT, "analysis", "tab_smoke50_cost_estimate.json")

METHODS = [
    "fixed_typed_mask",
    "fixed_delete",
    "single_op_pseudonymize",
    "multi_op_no_audit",
    "amo_deid_no_safety_net",
    "amo_deid",
]
AUDIT_METHODS = ("amo_deid_no_safety_net", "amo_deid")
METHOD_CONFIG_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "multi_op_no_audit": {"direct_safety_net": False,
                          "quasi_safety_net": False},
    "amo_deid_no_safety_net": {"direct_safety_net": False,
                               "quasi_safety_net": False},
    "amo_deid": {"direct_safety_net": True, "quasi_safety_net": True},
}
TRACK = {
    "name": "audit_augmented",
    "label": "审计增强轨道",
    "allow_new_spans": True,
    "allow_fp_correction": False,
    "claim": ("所有方法共享同一初始冻结检测；仅启用审计的方法可提交新增候选；"
              "直接标识符误报纠正默认关闭，评价的是补检增强策略。"),
}


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _overlap(a: int, b: int, spans: Sequence[Sequence[int]]) -> bool:
    return any(s < b and e > a for s, e in spans)


def _full_cover(a: int, b: int, spans: Sequence[Sequence[int]]) -> bool:
    if a >= b:
        return False
    covered = 0
    cursor = a
    for s, e in sorted((int(x[0]), int(x[1])) for x in spans):
        if e <= cursor:
            continue
        if s > cursor:
            break
        covered += min(e, b) - cursor
        cursor = min(e, b)
        if cursor >= b:
            break
    return covered >= (b - a)


def gold_mention_stats(doc: Dict[str, Any],
                       masked_spans: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """基于 TAB 逐 mention 标注计算补充的 mention 级/困难属性指标。

    所有计数为 TAB 原始 mention 标注（多 annotator 按官方 micro 口径累加）；
    主隐私指标仍以官方 evaluation.py 为准。
    """
    spans = [(int(a), int(b)) for a, b in masked_spans]
    stats: Dict[str, Any] = {
        "gold_mentions": 0,
        "direct_mentions": 0,
        "quasi_mentions": 0,
        "no_mask_mentions": 0,
        "direct_altered_any": 0,
        "direct_covered_full": 0,
        "quasi_altered_any": 0,
        "quasi_covered_full": 0,
        "no_mask_altered_any": 0,
        "confidential_mentions": 0,
        "confidential_required": 0,
        "confidential_required_untouched": 0,
        "confidential_no_mask": 0,
        "confidential_no_mask_altered": 0,
        "confidential_by_status": {},
    }
    for mention in doc["mentions"]:
        start, end = int(mention["start_offset"]), int(mention["end_offset"])
        identifier_type = str(mention["identifier_type"])
        status = str(mention["confidential_status"])
        touched = _overlap(start, end, spans)
        full = _full_cover(start, end, spans)
        stats["gold_mentions"] += 1
        if identifier_type == "DIRECT":
            stats["direct_mentions"] += 1
            stats["direct_altered_any"] += int(touched)
            stats["direct_covered_full"] += int(full)
        elif identifier_type == "QUASI":
            stats["quasi_mentions"] += 1
            stats["quasi_altered_any"] += int(touched)
            stats["quasi_covered_full"] += int(full)
        else:
            stats["no_mask_mentions"] += 1
            stats["no_mask_altered_any"] += int(touched)
        if status != "NOT_CONFIDENTIAL":
            stats["confidential_mentions"] += 1
            bucket = stats["confidential_by_status"].setdefault(
                status, {"required": 0, "required_untouched": 0,
                         "no_mask": 0, "no_mask_altered": 0})
            if identifier_type in ("DIRECT", "QUASI"):
                stats["confidential_required"] += 1
                bucket["required"] += 1
                if not touched:
                    stats["confidential_required_untouched"] += 1
                    bucket["required_untouched"] += 1
            else:
                stats["confidential_no_mask"] += 1
                bucket["no_mask"] += 1
                if touched:
                    stats["confidential_no_mask_altered"] += 1
                    bucket["no_mask_altered"] += 1
    def rate(num: int, den: int) -> float:
        return round(num / den, 6) if den else 0.0
    stats["direct_mention_recall_any"] = rate(
        stats["direct_altered_any"], stats["direct_mentions"])
    stats["direct_mention_recall_full"] = rate(
        stats["direct_covered_full"], stats["direct_mentions"])
    stats["quasi_mention_recall_any"] = rate(
        stats["quasi_altered_any"], stats["quasi_mentions"])
    stats["quasi_mention_recall_full"] = rate(
        stats["quasi_covered_full"], stats["quasi_mentions"])
    stats["no_mask_alteration_rate"] = rate(
        stats["no_mask_altered_any"], stats["no_mask_mentions"])
    stats["confidential_required_untouched_rate"] = rate(
        stats["confidential_required_untouched"],
        stats["confidential_required"])
    stats["confidential_no_mask_altered_rate"] = rate(
        stats["confidential_no_mask_altered"],
        stats["confidential_no_mask"])
    return stats


def aggregate_gold_mention_stats(
        per_doc: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    additive = [
        "gold_mentions", "direct_mentions", "quasi_mentions",
        "no_mask_mentions", "direct_altered_any", "direct_covered_full",
        "quasi_altered_any", "quasi_covered_full", "no_mask_altered_any",
        "confidential_mentions", "confidential_required",
        "confidential_required_untouched", "confidential_no_mask",
        "confidential_no_mask_altered",
    ]
    total: Dict[str, Any] = {key: 0 for key in additive}
    by_status: Dict[str, Dict[str, int]] = {}
    for item in per_doc:
        for key in additive:
            total[key] += int(item.get(key, 0))
        for status, counts in item.get("confidential_by_status", {}).items():
            bucket = by_status.setdefault(status, {
                "required": 0, "required_untouched": 0,
                "no_mask": 0, "no_mask_altered": 0})
            for key in bucket:
                bucket[key] += int(counts.get(key, 0))
    def rate(num: int, den: int) -> float:
        return round(num / den, 6) if den else 0.0
    total["direct_mention_recall_any"] = rate(
        total["direct_altered_any"], total["direct_mentions"])
    total["direct_mention_recall_full"] = rate(
        total["direct_covered_full"], total["direct_mentions"])
    total["quasi_mention_recall_any"] = rate(
        total["quasi_altered_any"], total["quasi_mentions"])
    total["quasi_mention_recall_full"] = rate(
        total["quasi_covered_full"], total["quasi_mentions"])
    total["no_mask_alteration_rate"] = rate(
        total["no_mask_altered_any"], total["no_mask_mentions"])
    total["confidential_required_untouched_rate"] = rate(
        total["confidential_required_untouched"],
        total["confidential_required"])
    total["confidential_no_mask_altered_rate"] = rate(
        total["confidential_no_mask_altered"],
        total["confidential_no_mask"])
    total["confidential_by_status"] = by_status
    return total


def candidate_quality(records: Sequence[Dict[str, Any]],
                      docs_by_id: Dict[str, Dict[str, Any]],
                      frozen: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """基于审计轮次记录统计候选建议与新增片段候选质量。

    质量对照只用于评价，不反馈给策略或提示词。
    """
    out: Dict[str, Any] = {}
    for method in METHODS:
        items = [r for r in records if r["method"] == method]
        if not items:
            continue
        suggestion_counts: Dict[str, int] = {}
        issue_counts: Dict[str, int] = {}
        new_span_status: Dict[str, int] = {}
        accepted_text_quality: Dict[str, int] = {}
        for record in items:
            doc = docs_by_id[record["doc_id"]]
            text = doc["text"]
            required_mentions = [
                m for m in doc["mentions"]
                if m["identifier_type"] in ("DIRECT", "QUASI")]
            required_spans = [
                (int(m["start_offset"]), int(m["end_offset"]))
                for m in required_mentions]
            frozen_list = frozen.get(record["doc_id"], [])
            for round_rec in record.get("rounds", []):
                for issue in round_rec.get("audit_issues", []) or []:
                    category = str(issue.get("category", "unknown"))
                    issue_counts[category] = issue_counts.get(category, 0) + 1
                for suggestion in round_rec.get(
                        "audit_suggestions", []) or []:
                    entity_id = str(suggestion.get("entity_id", ""))
                    action = str(suggestion.get("action", ""))
                    if entity_id.startswith(record["doc_id"] + "_e") and \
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
                    new_span_status[status] = (
                        new_span_status.get(status, 0) + 1)
                    if status == "accepted":
                        candidate_text = str(entry.get("text", ""))
                        exact = any(
                            candidate_text == text[m["start_offset"]:
                                                   m["end_offset"]]
                            for m in required_mentions)
                        substring = any(
                            candidate_text and (
                                candidate_text in text[m["start_offset"]:
                                                       m["end_offset"]]
                                or text[m["start_offset"]:m["end_offset"]]
                                in candidate_text)
                            for m in required_mentions)
                        if exact:
                            label = "accepted_exact_gold_mention_text"
                        elif substring:
                            label = "accepted_partial_gold_mention_text"
                        else:
                            label = "accepted_not_matching_gold_required_text"
                        accepted_text_quality[label] = (
                            accepted_text_quality.get(label, 0) + 1)
        out[method] = {
            "suggestion_target_action_counts": suggestion_counts,
            "issue_category_counts": issue_counts,
            "new_span_status_counts": new_span_status,
            "accepted_new_span_text_quality": accepted_text_quality,
        }
    return out


def api_summary(client: Optional[ChatClient]) -> Dict[str, Any]:
    if client is None:
        return {"available": False, "note": "provider=rule，无 API 调用"}
    entries = list(client.call_log)
    def describe(values: Sequence[float]) -> Dict[str, float]:
        if not values:
            return {"max": 0.0, "mean": 0.0}
        return {"max": round(max(values), 3),
                "mean": round(sum(values) / len(values), 3)}
    error_counts: Dict[str, int] = {}
    finish_counts: Dict[str, int] = {}
    for entry in entries:
        if not entry.get("ok"):
            err = entry.get("error_type") or "unknown"
            error_counts[err] = error_counts.get(err, 0) + 1
        finish = str(entry.get("finish_reason") or "")
        if finish:
            finish_counts[finish] = finish_counts.get(finish, 0) + 1
    return {
        "available": True,
        "model": client.model,
        "total_calls_recorded": len(entries),
        "successful_calls": sum(1 for e in entries if e.get("ok")),
        "failed_calls": sum(1 for e in entries if not e.get("ok")),
        "error_type_counts": error_counts,
        "finish_reason_counts": finish_counts,
        "timeout_count": error_counts.get("timeout", 0),
        "truncated_completion_count": finish_counts.get("length", 0),
        "usage": client.usage.as_dict(),
        "timeout_seconds": client.timeout,
        "max_calls": client.max_calls,
        "max_cost_cny": client.max_cost_cny,
        "prompt_tokens": describe(
            [e.get("prompt_tokens", 0) for e in entries]),
        "completion_tokens": describe(
            [e.get("completion_tokens", 0) for e in entries]),
        "request_chars": describe(
            [e.get("request_chars", 0) for e in entries]),
        "completion_chars": describe(
            [e.get("completion_chars", 0) for e in entries]),
        "latency_ms": describe([e.get("latency_ms", 0.0) for e in entries]),
        "failed_call_details": [
            {
                "call_index": e.get("call_index"),
                "context": e.get("context", {}),
                "error_type": e.get("error_type"),
                "error": e.get("error"),
                "http_status": e.get("http_status"),
                "latency_ms": e.get("latency_ms"),
                "finish_reason": e.get("finish_reason"),
            }
            for e in entries if not e.get("ok")
        ],
    }


def build_report(payload: Dict[str, Any]) -> str:
    meta = payload["run_meta"]
    lines = [
        "# TAB 50 篇 dev 工程冒烟报告（自动生成）",
        "",
        "- run_id：`{}`".format(meta["run_id"]),
        "- 冻结清单：`{}`（SHA256 `{}`）".format(
            meta["frozen_config"], meta["frozen_config_sha256"]),
        "- 数据：TAB {} / dev / {} 篇；test 未参与".format(
            meta["dataset_version"], meta["n_docs_requested"]),
        "- 检测器：`{}`（所有方法共享同一冻结检测）".format(
            meta["detector_version"]),
        "- 类型映射：`{}`；ORGANIZATION 保留，禁止 ORG→HOSPITAL".format(
            meta["type_map_version"]),
        "- 档位：{}；轨道：{}（{}）".format(
            meta["tier"], meta["track"], meta["track_label"]),
        "- 运行方式：provider={}，model={}，prompt={}，auditor={}，schema={}，config={}".format(
            meta["provider"], meta["model"], meta["prompt_version"],
            meta["auditor_version"], meta.get("schema_version", ""),
            meta["config_version"]),
        "- 输出控制：batch_size={}，batch_max_tokens={}，compact_retries={}".format(
            meta.get("audit_batch_size"), meta.get("audit_batch_max_tokens"),
            meta.get("audit_compact_retries")),
        "- 预算上限：max_calls={}，max_cost_cny=¥{}；未授权 1268 篇全量。".format(
            meta["max_calls"], meta["max_cost_cny"]),
        "- 共享审计轨迹：{}；{}".format(
            meta["shared_audit_trace"], meta["audit_trace_summary"]),
        "- C/D 轨迹一致性：{}".format(
            payload.get("trace_pairing", {})),
        "- 所有方法共享同一初始检测：{}（冻结检出 {}，均值 {:.2f}/篇）".format(
            meta["all_methods_share_detections"],
            meta["frozen_detection_total"],
            meta["frozen_detection_mean_per_doc"]),
        "",
        "## 1. 官方 evaluation.py 隐私/过度脱敏指标（真实 spaCy 后端）",
        "",
        "- 官方评价后端：`uses_real_spacy={}`，`shims_used={}`".format(
            meta["official_backend"]["uses_real_spacy"],
            meta["official_backend"]["shims_used"]),
        "",
        "| method | token_recall | mention_recall | recall_all | recall_direct | "
        "recall_quasi | token_precision | mention_precision | token_f1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        m = payload["official_evaluation"].get(method)
        if not m:
            continue
        lines.append(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | "
            "{:.6f} | {:.6f} | {:.6f} |".format(
                method, m.get("token_recall", 0.0),
                m.get("mention_recall", 0.0),
                m.get("recall_all_entities", 0.0),
                m.get("recall_direct_entities", 0.0),
                m.get("recall_quasi_entities", 0.0),
                m.get("token_precision", 0.0),
                m.get("mention_precision", 0.0),
                m.get("token_f1", 0.0)))
    lines.extend([
        "",
        "官方按实体类型 token recall：",
        "",
        "| method | " + " | ".join(
            ["CODE", "DATETIME", "DEM", "LOC", "MISC", "ORG", "PERSON",
             "QUANTITY"]) + " |",
        "|---|" + "---:|" * 8,
    ])
    for method in METHODS:
        m = payload["official_evaluation"].get(method)
        if not m:
            continue
        by_type = m.get("token_recall_by_type", {})
        lines.append("| {} | {} |".format(method, " | ".join(
            "{:.4f}".format(by_type.get(t, 0.0))
            for t in ("CODE", "DATETIME", "DEM", "LOC", "MISC", "ORG",
                      "PERSON", "QUANTITY"))))
    lines.extend([
        "",
        "## 2. 直接/准标识符与困难属性（补充 mention 级统计）",
        "",
        "| method | direct_recall_any | quasi_recall_any | "
        "confidential_required_untouched_rate | "
        "confidential_no_mask_altered_rate | no_mask_alteration_rate |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for method in METHODS:
        s = payload["gold_mention_stats"].get(method)
        if not s:
            continue
        lines.append("| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
            method, s.get("direct_mention_recall_any", 0.0),
            s.get("quasi_mention_recall_any", 0.0),
            s.get("confidential_required_untouched_rate", 0.0),
            s.get("confidential_no_mask_altered_rate", 0.0),
            s.get("no_mask_alteration_rate", 0.0)))
    lines.extend([
        "",
        "困难属性（confidential_status != NOT_CONFIDENTIAL）按状态细分（D: amo_deid）：",
        "",
        "| status | required | required_untouched | no_mask | no_mask_altered |",
        "|---|---:|---:|---:|---:|",
    ])
    d_stats = payload["gold_mention_stats"].get("amo_deid", {})
    for status, counts in sorted(
            d_stats.get("confidential_by_status", {}).items()):
        lines.append("| {} | {} | {} | {} | {} |".format(
            status, counts.get("required", 0),
            counts.get("required_untouched", 0),
            counts.get("no_mask", 0), counts.get("no_mask_altered", 0)))
    lines.extend([
        "",
        "## 2b. C/D 安全网配对分析（仅轨迹一致且两方法均成功的文档）",
        "",
    ])
    paired = payload.get("paired_analysis", {})
    lines.append("- 配对文档数：{}；doc_ids={}".format(
        paired.get("n_docs", 0), paired.get("doc_ids", [])))
    lines.append("")
    if paired.get("official"):
        lines.extend([
            "| method | token_recall | mention_recall | token_precision | "
            "token_f1 | recall_direct | recall_quasi |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method in ("amo_deid_no_safety_net", "amo_deid"):
            m = paired["official"].get(method)
            if not m:
                continue
            lines.append(
                "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | "
                "{:.6f} |".format(
                    method, m.get("token_recall", 0.0),
                    m.get("mention_recall", 0.0),
                    m.get("token_precision", 0.0),
                    m.get("token_f1", 0.0),
                    m.get("recall_direct_entities", 0.0),
                    m.get("recall_quasi_entities", 0.0)))
            lines.append("")
        lines.extend([
            "| method | direct_recall_any | quasi_recall_any | "
            "confidential_required_untouched_rate | "
            "confidential_no_mask_altered_rate | no_mask_alteration_rate |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method in ("amo_deid_no_safety_net", "amo_deid"):
            s = paired.get("gold_mention_stats", {}).get(method)
            if not s:
                continue
            lines.append(
                "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                    method, s.get("direct_mention_recall_any", 0.0),
                    s.get("quasi_mention_recall_any", 0.0),
                    s.get("confidential_required_untouched_rate", 0.0),
                    s.get("confidential_no_mask_altered_rate", 0.0),
                    s.get("no_mask_alteration_rate", 0.0)))
    else:
        lines.append("- 无可用于配对分析的轨迹一致成功文档。")
    lines.extend([
        "",
        "## 3. 候选质量（审计建议与新增片段候选；仅评价，不反馈策略）",
        "",
    ])
    for method, stats in payload["candidate_quality"].items():
        lines.append("### {}".format(method))
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(stats, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
    lines.extend([
        "## 4. API 调用、失败与真实成本",
        "",
        "### 分批/重试/截断/合并冲突诊断（按方法）",
        "",
        "```json",
        json.dumps(payload.get("audit_batch_summary", {}),
                   ensure_ascii=False, indent=2),
        "```",
        "",
        "```json",
        json.dumps(payload["api_summary"], ensure_ascii=False, indent=2),
        "```",
        "",
        "### 每个文档真实 token / 成本（按记录汇总）",
        "",
        "| doc_id | method | calls | prompt_tokens | completion_tokens | cost_cny | status | stop_reason |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ])
    for row in payload["per_doc_api_cost"]:
        lines.append("| {} | {} | {} | {} | {} | {:.6f} | {} | {} |".format(
            row["doc_id"], row["method"], row["api_calls"],
            row["prompt_tokens"], row["completion_tokens"],
            row["api_cost_cny"], row["status"], row["stop_reason"]))
    lines.extend(["", "### 成本对照预估（冻结估算文件）", ""])
    lines.append("```json")
    lines.append(json.dumps(payload["cost_comparison"], ensure_ascii=False,
                            indent=2))
    lines.append("```")
    lines.extend(["", "### 失败记录（保留，不删除不重选）", ""])
    if payload["failures"]:
        lines.append("```json")
        lines.append(json.dumps(payload["failures"], ensure_ascii=False,
                                indent=2))
        lines.append("```")
    else:
        lines.append("- 无文档级失败记录。")
    lines.extend([
        "",
        "## 5. 局限与声明",
        "",
        "- 本结果为 TAB 50 篇 dev 工程冒烟，不是 1268 篇全量实验；未自动启动全量。",
        "- 官方评价仅在 `uses_real_spacy=True` 且无 shim 时生成；旧 shim 本地规则"
        "基线结果保留在 `analysis/tab_smoke50_local_rule_eval.json` 作为工程记录。",
        "- TAB 仅用于非临床外部迁移验证；未使用临床 IE 模型评价 TAB 效用。",
        "- 本次采用显式升级的紧凑/分批版本（prompt/auditor/schema/config）；"
        "TAB 类型映射、冻结 50 篇与官方评价口径未调整；多 annotator 指标为"
        "官方 micro-average 口径。",
        "- C/D 安全网配对结论只看轨迹哈希一致且两方法均成功的文档；"
        "全量 50 篇指标单独报告，不混用。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TAB 50 篇 API 工程冒烟")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--dev", default=DEV_PATH)
    parser.add_argument("--provider", choices=["api", "rule"], default="api")
    parser.add_argument("--run-name", default="tab_smoke50_dev_api")
    parser.add_argument("--run-base", default=os.path.join(ROOT, "runs"))
    parser.add_argument("--tier", default="L2", choices=["L1", "L2", "L3"])
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-calls", type=int, default=150)
    parser.add_argument("--max-cost-cny", type=float, default=2.0)
    parser.add_argument("--price-in", type=float, default=1.0)
    parser.add_argument("--price-out", type=float, default=2.0)
    parser.add_argument("--max-consecutive-failures", type=int, default=10)
    parser.add_argument("--methods", default=",".join(METHODS))
    args = parser.parse_args()

    if os.path.exists(args.config):
        frozen_config = json.load(open(args.config, "r", encoding="utf-8"))
    else:
        raise SystemExit("缺少冻结清单：{}".format(args.config))
    frozen_sha = file_sha256(args.config)
    budget = frozen_config.get("budget", {})
    if args.provider == "api":
        # 冒烟预算不得超过冻结配置
        args.max_calls = min(args.max_calls, int(budget.get("max_calls", 150)))
        args.max_cost_cny = min(
            args.max_cost_cny, float(budget.get("max_cost_cny", 2.0)))
    doc_ids = [entry["doc_id"] for entry in frozen_config["documents"]]
    frozen_hashes = {
        entry["doc_id"]: entry["text_sha256"]
        for entry in frozen_config["documents"]}
    docs = load_tab(args.dev, doc_ids=doc_ids)
    docs_by_id = {doc["doc_id"]: doc for doc in docs}
    for doc_id in doc_ids:
        if docs_by_id[doc_id]["text_sha256"] != frozen_hashes[doc_id]:
            raise SystemExit("冻结样本文本哈希不一致：{}".format(doc_id))
    mapper = get_type_mapper()
    detector = TabRuleDetector()
    frozen_spans: Dict[str, List[Tuple[int, int]]] = {}
    frozen_json: Dict[str, List[Dict[str, Any]]] = {}
    for doc_id in doc_ids:
        detections = detector.detect(docs_by_id[doc_id]["text"])
        frozen_spans[doc_id] = [(d.start, d.end) for d in detections]
        frozen_json[doc_id] = [d.to_dict() for d in detections]
    detection_total = sum(len(v) for v in frozen_json.values())

    client: Optional[ChatClient] = None
    if args.provider == "api":
        client = ChatClient(
            max_calls=args.max_calls, max_cost_cny=args.max_cost_cny,
            price_in=args.price_in, price_out=args.price_out,
            timeout=args.timeout)
        ok, message = client.preflight()
        if not ok:
            print("API preflight 失败：{}".format(message))
            raise SystemExit(2)
        auditor = None  # 在 run_dir 确定后构造（trace path 在 run_dir 内）
    else:
        auditor = RuleAuditor()

    run_id = "tab50_{}_{}".format(
        datetime.datetime.now().strftime("%Y%m%dT%H%M%S"), args.provider)
    run_dir = new_run_dir(args.run_base, args.run_name)
    trace_path = os.path.join(run_dir, "audit_trace.jsonl")
    trace_store = AuditTraceStore(trace_path)
    if args.provider == "api":
        auditor = LLMAuditor(
            client, prompt_version=PROMPT_VERSION, trace_store=trace_store)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for method in methods:
        if method not in METHODS:
            raise SystemExit("未知方法：{}".format(method))

    config = PolicyConfig()
    config.validate()
    tier = Tier.parse(args.tier)
    engine = DeidEngine(config)
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    truncated = False
    truncation_reason = ""
    consecutive_failures = 0
    per_doc_api_cost: List[Dict[str, Any]] = []

    with open(os.path.join(run_dir, "frozen_detections.jsonl"), "w",
              encoding="utf-8") as handle:
        for doc_id in doc_ids:
            handle.write(json.dumps({
                "doc_id": doc_id,
                "detector_version": TAB_RULE_DETECTOR_VERSION,
                "type_map_version": mapper.version,
                "detections": frozen_json[doc_id],
            }, ensure_ascii=False) + "\n")

    with RunLogger(run_dir, run_id, store_text=False) as logger:
        logger.write_summary({
            "policy_config": config.to_dict(),
            "track": TRACK,
            "method_config_overrides": METHOD_CONFIG_OVERRIDES,
            "type_map_version": mapper.version,
            "frozen_detector_version": TAB_RULE_DETECTOR_VERSION,
            "frozen_config_sha256": frozen_sha,
        }, "config_snapshot.json")
        for method in methods:
            if truncated:
                break
            for doc_id in doc_ids:
                if truncated:
                    break
                doc = docs_by_id[doc_id]
                policy = build_policy(method, auditor=auditor)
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
                before_calls = client.usage.calls if client else 0
                before_prompt = client.usage.prompt_tokens if client else 0
                before_completion = (
                    client.usage.completion_tokens if client else 0)
                before_cost = client.usage.cost_cny if client else 0.0
                before_log = len(client.call_log) if client else 0
                result = engine.run_document(
                    doc_id=doc_id, text=doc["text"], detections=detections,
                    policy=policy, tier=tier, policy_name=method,
                    split="dev", seed=args.seed, enforce_guardrail=True,
                    config=method_config,
                    metadata={"vp_id": doc_id, "template": "tab_echr"})
                apply_versions(result, auditor)
                result.detector_version = TAB_RULE_DETECTOR_VERSION
                new_entries = (client.call_log[before_log:]
                               if client else [])
                for entry in new_entries:
                    entry["method"] = method
                if client:
                    result.metrics["api_calls"] = (
                        client.usage.calls - before_calls)
                    result.metrics["prompt_tokens"] = (
                        client.usage.prompt_tokens - before_prompt)
                    result.metrics["completion_tokens"] = (
                        client.usage.completion_tokens - before_completion)
                    result.metrics["api_cost_cny"] = round(
                        client.usage.cost_cny - before_cost, 6)
                else:
                    result.metrics["api_calls"] = 0
                    result.metrics["prompt_tokens"] = 0
                    result.metrics["completion_tokens"] = 0
                    result.metrics["api_cost_cny"] = 0.0
                masked = result.metrics.get("masked_original_spans", [])
                result.metrics["official_masked_spans_count"] = len(masked)
                result.metrics["n_chars"] = len(doc["text"])
                result.metrics["n_rule_detections"] = len(detections)
                result.metrics["gold_mention_stats"] = gold_mention_stats(
                    doc, masked)
                logger.log(result)
                record = result.to_public_dict()
                records.append(record)
                per_doc_api_cost.append({
                    "doc_id": doc_id, "method": method,
                    "api_calls": result.metrics["api_calls"],
                    "prompt_tokens": result.metrics["prompt_tokens"],
                    "completion_tokens": result.metrics["completion_tokens"],
                    "api_cost_cny": result.metrics["api_cost_cny"],
                    "status": result.status,
                    "stop_reason": result.metrics.get("stop_reason", ""),
                })
                if result.status != "ok":
                    failures.append({
                        "doc_id": doc_id, "method": method,
                        "status": result.status,
                        "stop_reason": result.metrics.get("stop_reason", ""),
                        "error": result.error,
                        "api_calls": result.metrics["api_calls"],
                    })
                if result.metrics.get("stop_reason") == "audit_failed":
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                if consecutive_failures >= args.max_consecutive_failures:
                    truncated = True
                    truncation_reason = "audit_transport_failure"
                    break
                if result.metrics.get("stop_reason") == "budget_exhausted":
                    truncated = True
                    truncation_reason = "api_budget_exhausted"
                    break
                if client and (client.usage.calls >= args.max_calls
                               or client.usage.cost_cny >= args.max_cost_cny):
                    truncated = True
                    truncation_reason = "api_cap_reached"
                    break

        # 保存所有 API 调用元数据（不含消息正文/密钥）
        if client is not None:
            with open(os.path.join(run_dir, "api_calls.jsonl"), "w",
                      encoding="utf-8") as handle:
                for entry in client.call_log:
                    handle.write(json.dumps(
                        entry, ensure_ascii=False) + "\n")

        # 官方评价：按方法对冻结 50 篇评价
        if not records:
            raise SystemExit("没有产生任何记录，无法进行官方评价")
        records_by_key = {
            (r["method"], r["doc_id"]): r for r in records}
        paired_doc_ids = []
        for doc_id in doc_ids:
            c_record = records_by_key.get(
                ("amo_deid_no_safety_net", doc_id))
            d_record = records_by_key.get(("amo_deid", doc_id))
            if c_record is None or d_record is None:
                continue
            if c_record.get("status") != "ok" or d_record.get("status") != "ok":
                continue
            c_hashes = c_record["metrics"].get("audit_trace_hashes", [])
            d_hashes = d_record["metrics"].get("audit_trace_hashes", [])
            if c_hashes and c_hashes == d_hashes:
                paired_doc_ids.append(doc_id)
        paired_doc_ids = sorted(paired_doc_ids)
        official_results: Dict[str, Any] = {}
        official_backend: Dict[str, Any] = {}
        paired_official: Dict[str, Any] = {}
        with TabOfficialEvaluator(args.dev, doc_ids=doc_ids) as evaluator:
            official_backend = dict(evaluator.backend)
            if not official_backend.get("uses_real_spacy") or \
                    official_backend.get("shims_used"):
                raise SystemExit(
                    "正式评价要求真实 spaCy 后端且无 shim：{}".format(
                        official_backend))
            for method in methods:
                method_records = [
                    r for r in records if r["method"] == method]
                spans_by_doc: Dict[str, List[List[int]]] = {}
                missing_docs = []
                by_id = {r["doc_id"]: r for r in method_records}
                for doc_id in doc_ids:
                    record = by_id.get(doc_id)
                    if record is None:
                        spans_by_doc[doc_id] = []
                        missing_docs.append(doc_id)
                    else:
                        spans_by_doc[doc_id] = [
                            [int(a), int(b)] for a, b in record["metrics"].get(
                                "masked_original_spans", [])]
                outcome = evaluator.evaluate(spans_by_doc)
                official_results[method] = outcome["measures"]
                official_results[method]["_missing_docs"] = missing_docs
            if paired_doc_ids:
                for method in ("amo_deid_no_safety_net", "amo_deid"):
                    if method not in methods:
                        continue
                    spans_by_doc = {}
                    for doc_id in paired_doc_ids:
                        record = records_by_key[(method, doc_id)]
                        spans_by_doc[doc_id] = [
                            [int(a), int(b)] for a, b in record["metrics"].get(
                                "masked_original_spans", [])]
                    outcome = evaluator.evaluate(spans_by_doc)
                    paired_official[method] = outcome["measures"]
        # 官方指标清理不可 JSON 序列化/内部字段
        official_summary = {}
        for method, measures in official_results.items():
            clean = {k: v for k, v in measures.items()
                     if not k.startswith("_")}
            official_summary[method] = clean
            official_summary[method]["missing_docs"] = measures.get(
                "_missing_docs", [])

        # 补充 mention 级指标聚合
        gold_summary: Dict[str, Any] = {}
        for method in methods:
            docs_stats = [
                r["metrics"].get("gold_mention_stats", {})
                for r in records if r["method"] == method]
            docs_stats = [item for item in docs_stats if item]
            if docs_stats:
                gold_summary[method] = aggregate_gold_mention_stats(docs_stats)
        paired_gold: Dict[str, Any] = {}
        if paired_doc_ids:
            paired_set = set(paired_doc_ids)
            for method in ("amo_deid_no_safety_net", "amo_deid"):
                if method not in methods:
                    continue
                docs_stats = [
                    r["metrics"].get("gold_mention_stats", {})
                    for r in records
                    if r["method"] == method
                    and r["doc_id"] in paired_set
                    and r["metrics"].get("gold_mention_stats")]
                if docs_stats:
                    paired_gold[method] = aggregate_gold_mention_stats(
                        docs_stats)
        paired_analysis = {
            "doc_ids": paired_doc_ids,
            "n_docs": len(paired_doc_ids),
            "official": paired_official,
            "gold_mention_stats": paired_gold,
            "note": ("安全网 C/D 配对结论仅基于轨迹哈希一致且两方法均成功的"
                     "文档；全量 50 篇指标仍单独报告。"),
        }
        audit_batch_summary = {}
        for method in methods:
            method_records = [
                r for r in records if r["method"] == method]
            if not method_records:
                continue
            audit_batch_summary[method] = {
                "batches": sum(
                    r["metrics"].get("audit_batch_count", 0)
                    for r in method_records),
                "retries": sum(
                    r["metrics"].get("audit_retry_count", 0)
                    for r in method_records),
                "truncated_responses": sum(
                    r["metrics"].get("audit_truncated_responses", 0)
                    for r in method_records),
                "merge_conflicts": sum(
                    r["metrics"].get("audit_merge_conflicts", 0)
                    for r in method_records),
            }

        candidate = candidate_quality(records, docs_by_id, frozen_json)
        api = api_summary(client)
        usage = (client.usage.as_dict() if client else {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "cost_cny": 0.0})
        n_docs_completed = len({r["doc_id"] for r in records})
        cost = dict(usage)
        cost["cost_per_doc_all_methods"] = round(
            usage["cost_cny"] / max(1, len(doc_ids)), 6)
        cost["cost_per_doc_with_api"] = round(
            usage["cost_cny"] / max(1, len(doc_ids)), 6)
        estimate_reference: Dict[str, Any] = {}
        if os.path.exists(ESTIMATE_PATH):
            with open(ESTIMATE_PATH, "r", encoding="utf-8") as handle:
                estimate_reference = json.load(handle)
        actual_calls_per_doc = round(
            usage.get("calls", 0) / max(1, len(doc_ids)), 3)
        scenarios = estimate_reference.get("scenarios", [])
        nearest = None
        if scenarios:
            nearest = min(
                scenarios,
                key=lambda s: abs(
                    float(s.get("calls_per_doc", 0.0)) - actual_calls_per_doc))
        cost_comparison = {
            "estimate_file": os.path.relpath(
                ESTIMATE_PATH, ROOT).replace("\\", "/"),
            "estimate_scenarios": scenarios,
            "actual_usage": usage,
            "actual_calls_per_doc": actual_calls_per_doc,
            "actual_cost_cny": usage.get("cost_cny", 0.0),
            "max_cost_cny": args.max_cost_cny,
            "within_budget": usage.get("cost_cny", 0.0) <= args.max_cost_cny,
            "nearest_estimate_scenario": nearest,
            "actual_minus_nearest_estimate_cny": (
                round(usage.get("cost_cny", 0.0) -
                      float(nearest.get("estimated_cost_cny", 0.0)), 6)
                if nearest else None),
            "note": "实际费用按 API usage 返回的 prompt/completion tokens 与"
                    "冻结单价 ¥1/¥2 每百万 token 计算；非供应商账单截图。",
        }
        # C/D 共享审计轨迹一致性
        c_hashes: Dict[str, List[str]] = {}
        d_hashes: Dict[str, List[str]] = {}
        for record in records:
            if record["method"] == "amo_deid_no_safety_net":
                c_hashes[record["doc_id"]] = list(
                    record.get("metrics", {}).get("audit_trace_hashes", []))
            elif record["method"] == "amo_deid":
                d_hashes[record["doc_id"]] = list(
                    record.get("metrics", {}).get("audit_trace_hashes", []))
        common_docs = sorted(set(c_hashes) & set(d_hashes))
        mismatched = [
            doc_id for doc_id in common_docs
            if c_hashes[doc_id] != d_hashes[doc_id]]
        trace_pairing_summary = {
            "available": bool(c_hashes and d_hashes),
            "common_docs": len(common_docs),
            "identical_trace_docs": len(common_docs) - len(mismatched),
            "mismatched_docs": mismatched,
            "c_only_docs": sorted(set(c_hashes) - set(d_hashes)),
            "d_only_docs": sorted(set(d_hashes) - set(c_hashes)),
            "paired_usable_docs": paired_doc_ids,
            "trace_store_summary": trace_store.summary(),
        }

        stops: Dict[str, Dict[str, int]] = {}
        for record in records:
            reason = str(record.get("metrics", {}).get("stop_reason", ""))
            stops.setdefault(record["method"], {})
            stops[record["method"]][reason] = (
                stops[record["method"]].get(reason, 0) + 1)
        # 每方法完成文档数 / 缺失文档
        method_completion = {}
        for method in methods:
            done = {r["doc_id"] for r in records if r["method"] == method}
            method_completion[method] = {
                "completed_docs": len(done),
                "missing_docs": [d for d in doc_ids if d not in done],
            }
        # 共享检测一致性检查
        detection_hash_consistency = {}
        for doc_id in doc_ids:
            hashes = {
                r["metrics"].get("detections_hash")
                for r in records if r["doc_id"] == doc_id}
            detection_hash_consistency[doc_id] = len(hashes) == 1
        meta = {
            "run_id": run_id,
            "corpus": "TAB",
            "dataset_version": TAB_VERSION,
            "split": "dev",
            "n_docs_requested": len(doc_ids),
            "n_docs_completed": n_docs_completed,
            "frozen_config": os.path.relpath(
                args.config, ROOT).replace("\\", "/"),
            "frozen_config_sha256": frozen_sha,
            "tier": tier.value,
            "seed": args.seed,
            "provider": args.provider,
            "model": (client.model if client else "rule-auditor"),
            "base_url_host": (
                client._base_url if client else ""),
            "methods": methods,
            "max_rounds": config.max_rounds,
            "max_calls": args.max_calls,
            "max_cost_cny": args.max_cost_cny,
            "price_in": args.price_in,
            "price_out": args.price_out,
            "config_version": CONFIG_VERSION,
            "prompt_version": resolve_versions(auditor)["prompt_version"],
            "auditor_version": resolve_versions(auditor)["auditor_version"],
            "schema_version": getattr(
                auditor, "schema_version", "legacy-or-rule"),
            "audit_batch_size": config.audit_batch_size,
            "audit_batch_max_tokens": config.audit_batch_max_tokens,
            "audit_compact_retries": config.audit_compact_retries,
            "detector_version": TAB_RULE_DETECTOR_VERSION,
            "type_map_version": mapper.version,
            "track": TRACK["name"],
            "track_label": TRACK["label"],
            "track_claim": TRACK["claim"],
            "shared_audit_trace": bool(trace_store is not None),
            "audit_trace_summary": trace_store.summary(),
            "official_backend": official_backend,
            "frozen_detection_total": detection_total,
            "frozen_detection_mean_per_doc": round(
                detection_total / len(doc_ids), 3),
            "all_methods_share_detections": all(
                detection_hash_consistency.values()),
            "detection_hash_consistency": detection_hash_consistency,
            "truncated": truncated,
            "truncation_reason": truncation_reason,
            "method_completion": method_completion,
        }
        payload = {
            "run_meta": meta,
            "official_evaluation": official_summary,
            "gold_mention_stats": gold_summary,
            "paired_analysis": paired_analysis,
            "candidate_quality": candidate,
            "trace_pairing": trace_pairing_summary,
            "audit_batch_summary": audit_batch_summary,
            "api_summary": api,
            "per_doc_api_cost": per_doc_api_cost,
            "cost": cost,
            "cost_comparison": cost_comparison,
            "stop_reasons": stops,
            "failures": failures,
            "limitations": [
                "TAB 50 篇 dev 工程冒烟，非 1268 篇全量实验；未自动启动全量。",
                "TAB 仅用于非临床外部迁移验证；未使用临床 IE 模型评价 TAB 效用。",
                "本次压缩/分批工程升级已显式升级 prompt/auditor/schema/config 版本；"
                "TAB 类型映射 tab_type_map_v1 与官方评价口径未调整。",
                "官方评价仅在真实 spaCy 后端、无 shim 时生成。",
                "困难属性与候选质量统计为补充分析，不改变官方 evaluation.py 主口径。",
                "C/D 安全网配对结论仅使用轨迹哈希一致且两方法均成功的文档。",
            ],
        }
        logger.write_summary(payload)
        # 审计轨迹保存在 run_dir 下（若没有调用则不存在）
        report = build_report(payload)
        with open(os.path.join(run_dir, "report.md"), "w",
                  encoding="utf-8") as handle:
            handle.write(report)
    print(report)
    print("运行目录：{}".format(run_dir))


if __name__ == "__main__":
    main()
