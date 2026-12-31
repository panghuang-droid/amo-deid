"""冻结 TAB 50 篇 API 工程冒烟样本清单，并估算 API 成本。

- 仅从 TAB dev 划分用固定随机种子抽取 50 篇；test 划分不参与冒烟选择。
- 清单写入 configs/tab_smoke50_dev.json，一经冻结不因冒烟结果修改。
- 成本估算基于冻结 50 篇的真实文本长度与规则检测器 A 的检测数量，
  使用与临床 test100 实测一致的单价口径（--price-in 1 --price-out 2 元/百万 token）
  以及 prompt/completion token 近似公式；仅为估算，不是实际账单。
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid.tab_detector import (TAB_RULE_DETECTOR_VERSION,  # noqa: E402
                                   TabRuleDetector)
from amo_deid.tab_loader import (TAB_REPO_COMMIT, TAB_VERSION,  # noqa: E402
                                 get_type_mapper, load_tab)

DEV_PATH = os.path.join("data", "TAB_repo", "echr_dev.json")
CONFIG_OUT = os.path.join("configs", "tab_smoke50_dev.json")
ESTIMATE_BASE = os.path.join("analysis", "tab_smoke50_cost_estimate")
SEED = 20261230
N_DOCS = 50
PRICE_IN = 1.0
PRICE_OUT = 2.0
MAX_COST_CNY = 2.0
MAX_CALLS = 150  # 50 篇 × 最多 3 轮；实际由费用上限与停止条件约束


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate_tokens(chars: int) -> int:
    return max(1, int(math.ceil(chars / 4.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="冻结 TAB 50 篇冒烟清单")
    parser.add_argument("--dev", default=DEV_PATH)
    parser.add_argument("--config-out", default=CONFIG_OUT)
    parser.add_argument("--estimate-base", default=ESTIMATE_BASE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-docs", type=int, default=N_DOCS)
    args = parser.parse_args()

    if os.path.exists(args.config_out):
        # 已冻结清单不得静默覆盖；显式删除/改名后才允许重新生成
        print("已存在冻结清单，拒绝覆盖：", args.config_out)
        raise SystemExit(2)

    with open(args.dev, "r", encoding="utf-8") as handle:
        raw_docs = json.load(handle)
    raw_by_id = {doc["doc_id"]: doc for doc in raw_docs}
    all_ids = sorted(raw_by_id.keys())
    if args.n_docs > len(all_ids):
        raise ValueError("请求篇数超过 dev 划分文档数")
    rng = random.Random(args.seed)
    selected_ids = sorted(rng.sample(all_ids, args.n_docs))
    docs = load_tab(args.dev, doc_ids=selected_ids)
    docs_by_id = {doc["doc_id"]: doc for doc in docs}
    detector = TabRuleDetector()
    type_mapper = get_type_mapper()

    doc_entries: List[Dict[str, Any]] = []
    detection_counts: List[int] = []
    text_tokens: List[int] = []
    total_mentions = 0
    for doc_id in selected_ids:
        doc = docs_by_id[doc_id]
        detected = detector.detect(doc["text"])
        detection_counts.append(len(detected))
        tokens = estimate_tokens(len(doc["text"]))
        text_tokens.append(tokens)
        total_mentions += len(doc["mentions"])
        doc_entries.append({
            "doc_id": doc_id,
            "split": "dev",
            "text_sha256": doc["text_sha256"],
            "n_chars": doc["n_chars"],
            "n_words": doc["n_words"],
            "n_annotators": doc["n_annotators"],
            "n_mentions": len(doc["mentions"]),
            "rule_detected_entities": len(detected),
            "estimated_text_tokens": tokens,
        })

    calls_rates = [1.0, 1.1, 2.0, 3.0]
    scenarios = []
    prompt_per_call = sum(
        tokens + 40 * count + 600
        for tokens, count in zip(text_tokens, detection_counts))
    completion_per_call = sum(
        25 * count + 150 for count in detection_counts)
    for rate in calls_rates:
        prompt_tokens = prompt_per_call * rate
        completion_tokens = completion_per_call * rate
        cost = (prompt_tokens / 1_000_000.0 * PRICE_IN +
                completion_tokens / 1_000_000.0 * PRICE_OUT)
        scenarios.append({
            "calls_per_doc": rate,
            "estimated_calls": round(args.n_docs * rate, 1),
            "prompt_tokens": round(prompt_tokens),
            "completion_tokens": round(completion_tokens),
            "estimated_cost_cny": round(cost, 4),
            "within_budget_2_cny": cost <= MAX_COST_CNY,
        })

    frozen_config = {
        "schema_version": "tab-smoke50-v1",
        "frozen_date": datetime.date.today().isoformat(),
        "purpose": "TAB 50 篇 API 工程冒烟（非正式全量实验；不授权 1268 篇全量运行）",
        "dataset": {
            "name": "TAB",
            "version": TAB_VERSION,
            "repo_commit": TAB_REPO_COMMIT,
            "split": "dev",
            "source_file": "data/TAB_repo/echr_dev.json",
            "source_file_sha256": sha256_file(args.dev),
        },
        "selection": {
            "method": "random.Random(seed).sample(sorted(dev doc_ids), 50) 后按 doc_id 排序",
            "seed": args.seed,
            "n_docs": args.n_docs,
            "split_choice_rationale": "从 dev 抽取，保持 test 划分完全未触碰；选定后冻结，结果无论好坏均保留，不据此调整 TAB 类型映射或提示词",
        },
        "frozen_versions": {
            "type_map_version": type_mapper.version,
            "rule_detector_version": TAB_RULE_DETECTOR_VERSION,
        },
        "budget": {
            "max_docs": args.n_docs,
            "max_calls": MAX_CALLS,
            "max_cost_cny": MAX_COST_CNY,
            "price_in_cny_per_million_tokens": PRICE_IN,
            "price_out_cny_per_million_tokens": PRICE_OUT,
            "full_1268_authorized": False,
        },
        "documents": doc_entries,
    }
    with open(args.config_out, "w", encoding="utf-8") as handle:
        json.dump(frozen_config, handle, ensure_ascii=False, indent=2)

    estimate = {
        "schema_version": "tab-smoke50-cost-estimate-v1",
        "generated_for": args.config_out,
        "frozen_config_sha256": sha256_file(args.config_out),
        "price_assumptions": {
            "price_in_cny_per_million_tokens": PRICE_IN,
            "price_out_cny_per_million_tokens": PRICE_OUT,
            "prompt_token_formula": "ceil(chars/4) + 40*detected_entities + 600（每文档每次调用）",
            "completion_token_formula": "25*detected_entities + 150（每文档每次调用）",
            "calibration_reference": "临床 test100 实测 110 次调用、prompt 124,291、completion 112,034、¥0.348359（同一单价口径与近似公式）",
            "cost_is_estimate_not_bill": True,
        },
        "sample_stats": {
            "n_docs": len(docs),
            "total_chars": sum(doc["n_chars"] for doc in docs),
            "mean_chars": round(sum(doc["n_chars"] for doc in docs) / len(docs), 1),
            "max_chars": max(doc["n_chars"] for doc in docs),
            "total_mentions": total_mentions,
            "mean_mentions_per_doc": round(total_mentions / len(docs), 1),
            "total_rule_detected_entities": sum(detection_counts),
            "mean_rule_detected_entities": round(
                sum(detection_counts) / len(detection_counts), 2),
            "min_rule_detected_entities": min(detection_counts),
            "max_rule_detected_entities": max(detection_counts),
            "total_estimated_text_tokens": sum(text_tokens),
            "mean_estimated_text_tokens": round(
                sum(text_tokens) / len(text_tokens), 1),
            "max_estimated_text_tokens": max(text_tokens),
        },
        "budget": frozen_config["budget"],
        "scenarios": scenarios,
    }
    with open(args.estimate_base + ".json", "w", encoding="utf-8") as handle:
        json.dump(estimate, handle, ensure_ascii=False, indent=2)

    lines = [
        "# TAB 50 篇 API 工程冒烟成本估算（自动生成）",
        "",
        "- 冻结清单：`{}`".format(args.config_out),
        "- 清单 SHA256：`{}`".format(estimate["frozen_config_sha256"]),
        "- 只从 dev 抽取（seed={}），test 未触碰；结果无论好坏均保留，"
        "不据此调整 TAB 类型映射或提示词。".format(args.seed),
        "- 预算硬上限：**¥{:.2f}**，max_calls={}，不授权 1268 篇全量。".format(
            MAX_COST_CNY, MAX_CALLS),
        "",
        "## 样本统计（真实计算）",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        "| 文档数 | {} |".format(estimate["sample_stats"]["n_docs"]),
        "| 总字符数 | {} |".format(estimate["sample_stats"]["total_chars"]),
        "| 字符均值 | {} |".format(estimate["sample_stats"]["mean_chars"]),
        "| 字符最大值 | {} |".format(estimate["sample_stats"]["max_chars"]),
        "| 总 mention 数（TAB 标注） | {} |".format(total_mentions),
        "| mention/篇均值 | {} |".format(
            estimate["sample_stats"]["mean_mentions_per_doc"]),
        "| 规则检测器 A 检出实体总数 | {} |".format(
            estimate["sample_stats"]["total_rule_detected_entities"]),
        "| 规则检测器 A 检出/篇均值 | {} |".format(
            estimate["sample_stats"]["mean_rule_detected_entities"]),
        "| 估算文本 token 均值（chars/4） | {} |".format(
            estimate["sample_stats"]["mean_estimated_text_tokens"]),
        "| 估算文本 token 最大值 | {} |".format(
            estimate["sample_stats"]["max_estimated_text_tokens"]),
        "",
        "## 费用情景（单价：输入 ¥1 / 输出 ¥2 每百万 token）",
        "",
        "| 假设调用数/篇 | 估算调用次数 | prompt tokens | completion tokens | 估算费用（元） | ≤¥2 上限 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for scenario in scenarios:
        lines.append("| {} | {} | {} | {} | {:.4f} | {} |".format(
            scenario["calls_per_doc"], scenario["estimated_calls"],
            scenario["prompt_tokens"], scenario["completion_tokens"],
            scenario["estimated_cost_cny"],
            "是" if scenario["within_budget_2_cny"] else "否"))
    lines.extend([
        "",
        "> 以上为按临床 test100 实测标定的公式估算（含文本 token 与实体清单 token），"
        "不是实际 API 账单；实际运行必须由 runner 的 `--max-cost-cny 2.0` "
        "与 `--max-calls 150` 硬停止。",
        "> 当前工作区未检测到 `AMO_DEID_API_KEY`，且按流程先汇报本清单与成本估算；"
        "API 冒烟尚未运行。",
        "",
    ])
    with open(args.estimate_base + ".md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print("frozen config:", args.config_out)
    print("estimate json/md:", args.estimate_base + ".json / .md")
    print("selected docs:", len(selected_ids))
    print("detections mean:", estimate["sample_stats"]["mean_rule_detected_entities"])
    print("cost 1 call/doc:", scenarios[0]["estimated_cost_cny"])
    print("cost 3 calls/doc:", scenarios[-1]["estimated_cost_cny"])


if __name__ == "__main__":
    main()
