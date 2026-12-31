"""ASQ-PHI 独立压力测试集加载器（只读，不改原始 JSONL）。

ASQ-PHI 是冻结的外部压力测试集：不参与训练、调参、提示词优化或算子选择。
本模块只做类型映射与结构校验，并保留可追溯字段。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

ASQ_VERSION = "asq-phi-v1"
ASQ_SOURCE = "ASQ-PHI"

# ASQ 原始 13 类标识符 -> 内部类型。所有方法共享同一映射，不得按结果调整。
ASQ_TYPE_MAP: Dict[str, Dict[str, Any]] = {
    "NAME": {"internal": "NAME", "risk": "direct", "in_l2": True,
             "ambiguity": ""},
    "GEOGRAPHIC_LOCATION": {"internal": "HOSPITAL|GEOGRAPHIC_LOCATION",
                            "risk": "direct|quasi", "in_l2": True,
                            "ambiguity": "同一原始类型同时包含机构与地点，"
                                         "按文本后缀确定性拆分：含 "
                                         "Hospital/Clinic/Center/Health System "
                                         "等 -> HOSPITAL(DIRECT)，其余 -> "
                                         "GEOGRAPHIC_LOCATION(QUASI)"},
    "DATE": {"internal": "DATE", "risk": "direct_date", "in_l2": True,
             "ambiguity": ""},
    "UNIQUE_IDENTIFIER": {"internal": "ID_NUMBER", "risk": "direct",
                          "in_l2": True,
                          "ambiguity": "设备/编号类未细分，统一按 ID_NUMBER "
                                       "处理，可能包含弱标识符"},
    "MEDICAL_RECORD_NUMBER": {"internal": "MRN", "risk": "direct",
                              "in_l2": True, "ambiguity": ""},
    "EMAIL_ADDRESS": {"internal": "EMAIL", "risk": "direct", "in_l2": True,
                      "ambiguity": ""},
    "HEALTH_PLAN_BENEFICIARY_NUMBER": {
        "internal": "ID_NUMBER", "risk": "direct", "in_l2": True,
        "ambiguity": "保险计划号并入 ID_NUMBER，类型信息损失"},
    "PHONE_NUMBER": {"internal": "PHONE", "risk": "direct", "in_l2": True,
                     "ambiguity": ""},
    "SOCIAL_SECURITY_NUMBER": {"internal": "SSN", "risk": "direct",
                               "in_l2": True, "ambiguity": ""},
    "ACCOUNT_NUMBER": {"internal": "ID_NUMBER", "risk": "direct",
                       "in_l2": True,
                       "ambiguity": "账号并入 ID_NUMBER，类型信息损失"},
    "CERTIFICATE_LICENSE_NUMBER": {"internal": "ID_NUMBER", "risk": "direct",
                                   "in_l2": True,
                                   "ambiguity": "执照号并入 ID_NUMBER，"
                                                "类型信息损失"},
    "IP_ADDRESS": {"internal": "ID_NUMBER", "risk": "direct", "in_l2": True,
                   "ambiguity": "内部无独立 IP 类型，按 ID_NUMBER 处理"},
    "FAX_NUMBER": {"internal": "PHONE", "risk": "direct", "in_l2": True,
                   "ambiguity": "传真并入 PHONE，类型信息损失"},
}

FACILITY_PATTERN = re.compile(
    r"(hospital|clinic|medical cent|health system|health centre|health center|"
    r"infirmary|medical group|practice|pharmacy|laborator|imaging cent)", re.I)


def map_entity_type(raw_type: str, surface: str) -> Tuple[str, str]:
    """返回 (内部类型, 备注)。未知类型抛错，避免静默丢弃 PHI。"""
    entry = ASQ_TYPE_MAP.get(raw_type)
    if entry is None:
        raise ValueError("ASQ 原始类型未映射：{}".format(raw_type))
    if raw_type == "GEOGRAPHIC_LOCATION":
        if FACILITY_PATTERN.search(surface or ""):
            return "HOSPITAL", "facility_suffix"
        return "GEOGRAPHIC_LOCATION", "place"
    return entry["internal"], ""


def load_asq(path: str,
             limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """读取 ASQ-PHI 并转换为内部语料格式（只读原文件）。"""
    docs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            text = raw["text"]
            entities = raw.get("entities", [])
            phi: List[Dict[str, Any]] = []
            for index, entity in enumerate(entities):
                start, end = int(entity["start"]), int(entity["end"])
                if not (0 <= start < end <= len(text)):
                    raise ValueError("{} 实体偏移越界：{}".format(
                        raw["id"], entity))
                if text[start:end] != entity["text"]:
                    raise ValueError("{} 实体文本与偏移不一致：{}".format(
                        raw["id"], entity))
                internal, note = map_entity_type(entity["type"], entity["text"])
                phi.append({
                    "type": internal, "text": entity["text"],
                    "start": start, "end": end,
                    "original_type": entity["type"],
                    "mapping_note": note,
                    "entity_index": index,
                })
            surfaces: Dict[str, int] = {}
            for item in phi:
                surfaces[item["text"]] = surfaces.get(item["text"], 0) + 1
            for item in phi:
                item["occurrences"] = surfaces[item["text"]]
            is_hn = bool(raw.get("is_hard_negative"))
            doc = {
                "doc_id": raw["id"],
                "corpus_version": ASQ_VERSION,
                "source": raw.get("source", ASQ_SOURCE),
                "split": "asq",
                "vp_id": raw["id"],          # 每条独立聚类，避免跨文档泄漏
                "stratum": "asq_hard_negative" if is_hn else "asq_phi_positive",
                "is_hard_negative": is_hn,
                "text": text,
                "phi": phi,
                "clinical_terms": [],
                # 困难负样本无片段级标注：整句作为受保护片段，任何改动即计为被改
                "hard_negatives": ([{"text": text, "start": 0,
                                     "end": len(text), "type": "HARD_NEGATIVE"}]
                                   if is_hn else []),
                "apostrophes_preserved": ("'" in text or "’" in text),
            }
            docs.append(doc)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def summarize(docs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """数据核查摘要：计数、类型分布、重复提及、撇号与非 ASCII 情况。"""
    docs = list(docs)
    type_counts: Dict[str, int] = {}
    original_counts: Dict[str, int] = {}
    repeated = 0
    apostrophe = 0
    non_ascii = 0
    entities = 0
    for doc in docs:
        entities += len(doc["phi"])
        for item in doc["phi"]:
            type_counts[item["type"]] = type_counts.get(item["type"], 0) + 1
            key = item.get("original_type", item["type"])
            original_counts[key] = original_counts.get(key, 0) + 1
            if item.get("occurrences", 1) > 1:
                repeated += 1
        apostrophe += int(doc.get("apostrophes_preserved", False))
        non_ascii += int(any(ord(ch) > 127 for ch in doc["text"]))
    return {
        "records": len(docs),
        "phi_positive": sum(1 for d in docs if not d["is_hard_negative"]),
        "hard_negatives": sum(1 for d in docs if d["is_hard_negative"]),
        "entities": entities,
        "internal_type_counts": type_counts,
        "original_type_counts": original_counts,
        "entities_with_repeated_surface": repeated,
        "docs_with_apostrophes": apostrophe,
        "docs_with_non_ascii": non_ascii,
    }
