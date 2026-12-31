"""TAB（Text Anonymization Benchmark）只读加载与冻结类型映射。

设计约束（与 TAB 外部迁移验证方案一致）：
1. 不修改原始 JSON；加载器只读文件，并在输出中保留原始 mention 字段
   （identifier_type、confidential_status、edit_type、entity_id、
   entity_mention_id、related_mentions 等）。
2. 逐 mention 保留 TAB 的 DIRECT / QUASI / NO_MASK；mask_required 与
   is_direct 只由 identifier_type 决定，绝不根据 PERSON/ORG/LOC/DEM 等语义
   类型推断。
3. ORG 只映射为通用 ORGANIZATION，禁止 ORG→HOSPITAL。
4. DEM 按子类处理（年龄→AGE、职业/教育→OCCUPATION、其余→DEMOGRAPHIC），
   并始终记录 dem_subtype，禁止统一映射为 AGE 或 OCCUPATION。
5. MISC / QUANTITY（以及任何未知类型）不映射但绝不静默丢弃：mention 保留在
   输出中，并显式列入文档级 unmapped_types。
6. 保留 task 中的需保护人员、meta.applicant、共指关系（entity_id /
   related_mentions）、机密属性与 quality_checked。
"""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

TAB_VERSION = "tab-v1.0"
TAB_SOURCE = "TAB"
TAB_REPO_COMMIT = "558e09e26d6b36f5f78440074e6a233946d98bd9"
TAB_SPLITS = ("train", "dev", "test")
TAB_ENTITY_TYPES = (
    "PERSON", "CODE", "LOC", "ORG", "DEM", "DATETIME", "QUANTITY", "MISC")
TAB_IDENTIFIER_TYPES = ("DIRECT", "QUASI", "NO_MASK")
TAB_REQUIRED_MENTION_KEYS = (
    "entity_type", "entity_mention_id", "start_offset", "end_offset",
    "span_text", "edit_type", "identifier_type", "entity_id",
    "confidential_status")
TAB_REQUIRED_DOC_KEYS = (
    "doc_id", "text", "annotations", "dataset_type", "task", "meta",
    "quality_checked")

DEFAULT_TYPE_MAP_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs", "tab_type_map_v1.json")


def _default_type_map_path(path: Optional[str] = None) -> str:
    return path or DEFAULT_TYPE_MAP_PATH


class TabTypeMapper:
    """由 configs/tab_type_map_v1.json 驱动的确定性映射器。"""

    def __init__(self, spec: Dict[str, Any]) -> None:
        if not isinstance(spec, dict):
            raise ValueError("TAB 类型映射顶层必须是 JSON 对象")
        for key in ("version", "identifier_type_semantics",
                    "entity_type_rules", "unmapped_entity_types"):
            if key not in spec:
                raise ValueError("TAB 类型映射缺少字段：{}".format(key))
        self.spec = spec
        self.version = str(spec["version"])
        semantics = spec["identifier_type_semantics"]
        for identifier_type in TAB_IDENTIFIER_TYPES:
            if identifier_type not in semantics:
                raise ValueError(
                    "identifier_type_semantics 缺少 {}".format(identifier_type))
            entry = semantics[identifier_type]
            if not isinstance(entry, dict) or not isinstance(
                    entry.get("mask_required"), bool) or not isinstance(
                    entry.get("is_direct"), bool):
                raise ValueError(
                    "identifier_type_semantics[{}] 格式非法".format(
                        identifier_type))
        self.semantics = semantics
        self.unmapped_entity_types: Set[str] = set(
            spec["unmapped_entity_types"])
        self.rules: Dict[str, Dict[str, Any]] = spec["entity_type_rules"]
        if not isinstance(self.rules, dict):
            raise ValueError("entity_type_rules 必须是对象")

        # 硬性约束：ORG 不得映射为 HOSPITAL
        org_rule = self.rules.get("ORG")
        if org_rule is not None:
            if org_rule.get("internal_type") == "HOSPITAL":
                raise ValueError("禁止 ORG→HOSPITAL：ORG 必须映射为通用 ORGANIZATION")
            forbidden = set(org_rule.get("forbidden_internal_types", []))
            if "HOSPITAL" not in forbidden and org_rule.get(
                    "internal_type") != "ORGANIZATION":
                raise ValueError("ORG 规则必须使用 ORGANIZATION 并禁止 HOSPITAL")
            for item in org_rule.get("pattern_rules", []) or []:
                if item.get("internal_type") == "HOSPITAL":
                    raise ValueError("禁止 ORG→HOSPITAL")

        self._code_rules: List[Tuple[str, Any]] = []
        code_rule = self.rules.get("CODE", {})
        for item in code_rule.get("pattern_rules", []) or []:
            self._code_rules.append((
                str(item["internal_type"]), re.compile(str(item["regex"]))))
        self._loc_address_re = (
            re.compile(str(self.rules["LOC"]["address_regex"]), re.IGNORECASE)
            if "LOC" in self.rules and "address_regex" in self.rules["LOC"]
            else None)

        dem_rule = self.rules.get("DEM", {})
        self._dem_default_subtype = str(
            dem_rule.get("default_subtype", "OTHER_DEMOGRAPHIC"))
        self._dem_default_internal = str(
            dem_rule.get("default_internal_type", "DEMOGRAPHIC"))
        self._dem_subtypes: List[Dict[str, Any]] = []
        for item in dem_rule.get("subtypes", []) or []:
            regexes = [re.compile(str(pattern), re.IGNORECASE)
                       for pattern in item.get("regexes", []) or []]
            confidential = set(item.get("confidential_status", []) or [])
            if not regexes and not confidential:
                raise ValueError("DEM 子类规则缺少 regex 或 confidential_status：{}".format(
                    item.get("subtype")))
            self._dem_subtypes.append({
                "subtype": str(item["subtype"]),
                "internal_type": str(item["internal_type"]),
                "regexes": regexes,
                "confidential_status": confidential,
            })

    @classmethod
    def from_file(cls, path: Optional[str] = None) -> "TabTypeMapper":
        target = _default_type_map_path(path)
        with open(target, "r", encoding="utf-8") as handle:
            spec = json.load(handle)
        return cls(spec)

    # -- 映射 ---------------------------------------------------------------
    def map(self, raw_type: str, surface: str, identifier_type: str,
            confidential_status: str = "NOT_CONFIDENTIAL") -> Dict[str, Any]:
        if not isinstance(raw_type, str) or not raw_type:
            raise ValueError("原始 entity_type 必须是非空字符串")
        if identifier_type not in TAB_IDENTIFIER_TYPES:
            raise ValueError("非法 identifier_type：{}".format(identifier_type))
        if not isinstance(surface, str):
            raise ValueError("surface 必须是字符串")
        semantic = self.semantics[identifier_type]
        result: Dict[str, Any] = {
            "raw_type": raw_type,
            "identifier_type": identifier_type,
            "mask_required": bool(semantic["mask_required"]),
            "is_direct": bool(semantic["is_direct"]),
            "internal_type": None,
            "mapping_status": "mapped",
            "dem_subtype": None,
            "mapping_note": "",
        }
        if raw_type in self.unmapped_entity_types:
            result["mapping_status"] = "unmapped"
            result["mapping_note"] = "listed_unmapped_entity_type"
            return result
        rule = self.rules.get(raw_type)
        if rule is None:
            result["mapping_status"] = "unmapped"
            result["mapping_note"] = "unknown_entity_type"
            return result

        if raw_type == "CODE":
            for internal_type, pattern in self._code_rules:
                if pattern.search(surface):
                    result["internal_type"] = internal_type
                    result["mapping_note"] = "code_pattern:" + internal_type
                    return result
            result["internal_type"] = str(
                rule.get("default_internal_type", "ID_NUMBER"))
            result["mapping_note"] = "code_default"
            return result

        if raw_type == "LOC":
            if self._loc_address_re is not None and self._loc_address_re.search(
                    surface):
                result["internal_type"] = str(
                    rule.get("address_internal_type", "ADDRESS"))
                result["mapping_note"] = "loc_address_pattern"
            else:
                result["internal_type"] = str(
                    rule.get("default_internal_type",
                             "GEOGRAPHIC_LOCATION"))
                result["mapping_note"] = "loc_default"
            return result

        if raw_type == "DEM":
            for item in self._dem_subtypes:
                matched = confidential_status in item["confidential_status"]
                if not matched:
                    matched = any(pattern.search(surface)
                                  for pattern in item["regexes"])
                if matched:
                    result["dem_subtype"] = item["subtype"]
                    result["internal_type"] = item["internal_type"]
                    result["mapping_note"] = "dem_subtype:" + item["subtype"]
                    return result
            result["dem_subtype"] = self._dem_default_subtype
            result["internal_type"] = self._dem_default_internal
            result["mapping_note"] = "dem_default"
            return result

        internal_type = str(rule.get("internal_type", ""))
        if not internal_type:
            raise ValueError("规则 {} 缺少 internal_type".format(raw_type))
        if raw_type == "ORG" and internal_type == "HOSPITAL":
            raise ValueError("禁止 ORG→HOSPITAL")
        result["internal_type"] = internal_type
        result["mapping_note"] = "entity_type_rule"
        return result


_MAPPER_CACHE: Dict[str, TabTypeMapper] = {}


def get_type_mapper(path: Optional[str] = None) -> TabTypeMapper:
    target = os.path.abspath(_default_type_map_path(path))
    if target not in _MAPPER_CACHE:
        _MAPPER_CACHE[target] = TabTypeMapper.from_file(target)
    return _MAPPER_CACHE[target]


def map_tab_entity(raw_type: str, surface: str, identifier_type: str,
                   confidential_status: str = "NOT_CONFIDENTIAL",
                   type_map_path: Optional[str] = None) -> Dict[str, Any]:
    return get_type_mapper(type_map_path).map(
        raw_type, surface, identifier_type, confidential_status)


# ---------------------------------------------------------------------------
# 结构校验
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_mention(text: str, mention: Dict[str, Any],
                  seen_mention_ids: Optional[Set[str]] = None) -> List[str]:
    """返回单个 mention 的完整性错误列表（空列表表示通过）。"""
    errors: List[str] = []
    if not isinstance(mention, dict):
        return ["mention 不是对象"]
    for key in TAB_REQUIRED_MENTION_KEYS:
        if key not in mention:
            errors.append("缺少字段:" + key)
    if errors:
        return errors
    if not isinstance(mention["entity_type"], str) or not mention["entity_type"]:
        errors.append("entity_type 非字符串或为空")
    if mention["identifier_type"] not in TAB_IDENTIFIER_TYPES:
        errors.append("非法 identifier_type:" + str(mention["identifier_type"]))
    start, end = mention["start_offset"], mention["end_offset"]
    if not _is_int(start) or not _is_int(end):
        errors.append("start/end 非整数")
    elif not (0 <= start < end <= len(text)):
        errors.append("偏移越界:{}:{}".format(start, end))
    elif text[start:end] != mention["span_text"]:
        errors.append("span_text 与偏移不一致")
    if not isinstance(mention["span_text"], str):
        errors.append("span_text 非字符串")
    if not isinstance(mention["entity_id"], str) or not mention["entity_id"]:
        errors.append("entity_id 为空")
    if not isinstance(mention["entity_mention_id"], str) or not mention[
            "entity_mention_id"]:
        errors.append("entity_mention_id 为空")
    if not isinstance(mention["confidential_status"], str):
        errors.append("confidential_status 非字符串")
    if seen_mention_ids is not None:
        mention_id = mention.get("entity_mention_id")
        if mention_id in seen_mention_ids:
            errors.append("entity_mention_id 重复:" + str(mention_id))
        else:
            seen_mention_ids.add(mention_id)
    return errors


def validate_tab_file(path: str) -> Dict[str, Any]:
    """对原始 TAB JSON 做只读完整性核查并返回统计摘要。"""
    with open(path, "r", encoding="utf-8") as handle:
        raw_docs = json.load(handle)
    if not isinstance(raw_docs, list):
        raise ValueError("TAB 文件顶层必须是 JSON 列表")
    problems: Dict[str, int] = {}
    problem_examples: List[Dict[str, Any]] = []
    doc_ids: Set[str] = set()
    duplicate_doc_ids = 0
    missing_doc_keys = 0
    mention_count = 0
    annotator_entries = 0
    multi_annotator_docs = 0
    mention_id_duplicates = 0
    related_mentions_count = 0
    related_mentions_type_mismatch = 0
    entity_type_counts: Dict[str, int] = {}
    identifier_type_counts: Dict[str, int] = {}
    confidential_counts: Dict[str, int] = {}
    edit_type_counts: Dict[str, int] = {}
    docs_missing_protected_person = 0
    protected_person_mismatch = 0
    splits: Dict[str, int] = {}

    for doc in raw_docs:
        if not isinstance(doc, dict):
            problems["doc_not_object"] = problems.get("doc_not_object", 0) + 1
            continue
        missing = [key for key in TAB_REQUIRED_DOC_KEYS if key not in doc]
        if missing:
            missing_doc_keys += 1
            problems["missing_doc_keys"] = problems.get("missing_doc_keys", 0) + 1
            if len(problem_examples) < 10:
                problem_examples.append({
                    "doc_id": doc.get("doc_id"),
                    "error": "missing_doc_keys:" + ",".join(missing)})
            continue
        doc_id = doc["doc_id"]
        if doc_id in doc_ids:
            duplicate_doc_ids += 1
            problems["duplicate_doc_id"] = problems.get(
                "duplicate_doc_id", 0) + 1
        doc_ids.add(doc_id)
        split = doc.get("dataset_type")
        splits[str(split)] = splits.get(str(split), 0) + 1
        task_person = None
        task = doc.get("task")
        if isinstance(task, str) and ":" in task:
            task_person = task.rsplit(":", 1)[1].strip()
        meta = doc.get("meta")
        meta_applicant = meta.get("applicant") if isinstance(meta, dict) else None
        if not task_person and not meta_applicant:
            docs_missing_protected_person += 1
        if task_person and meta_applicant and task_person != meta_applicant:
            protected_person_mismatch += 1
        annotations = doc.get("annotations")
        if not isinstance(annotations, dict) or not annotations:
            problems["invalid_annotations"] = problems.get(
                "invalid_annotations", 0) + 1
            continue
        if len(annotations) > 1:
            multi_annotator_docs += 1
        seen_mention_ids: Set[str] = set()
        for annotator, ann in annotations.items():
            annotator_entries += 1
            if not isinstance(ann, dict) or "entity_mentions" not in ann:
                problems["annotation_missing_entity_mentions"] = problems.get(
                    "annotation_missing_entity_mentions", 0) + 1
                continue
            for mention in ann.get("entity_mentions", []):
                mention_count += 1
                errors = check_mention(doc["text"], mention, seen_mention_ids)
                if errors:
                    for error in errors:
                        key = error.split(":")[0]
                        problems[key] = problems.get(key, 0) + 1
                    if "entity_mention_id 重复" in errors:
                        mention_id_duplicates += 1
                    if len(problem_examples) < 10:
                        problem_examples.append({
                            "doc_id": doc_id,
                            "annotator": annotator,
                            "mention_id": mention.get("entity_mention_id"),
                            "errors": errors})
                    continue
                entity_type_counts[str(mention["entity_type"])] = (
                    entity_type_counts.get(str(mention["entity_type"]), 0) + 1)
                identifier_type_counts[str(mention["identifier_type"])] = (
                    identifier_type_counts.get(
                        str(mention["identifier_type"]), 0) + 1)
                confidential_counts[str(mention["confidential_status"])] = (
                    confidential_counts.get(
                        str(mention["confidential_status"]), 0) + 1)
                edit_type_counts[str(mention["edit_type"])] = (
                    edit_type_counts.get(str(mention["edit_type"]), 0) + 1)
                if "related_mentions" in mention:
                    related_mentions_count += 1
                    if not isinstance(mention["related_mentions"],
                                      (list, str)):
                        related_mentions_type_mismatch += 1

    return {
        "path": path,
        "n_docs": len(raw_docs),
        "documents_by_split": splits,
        "doc_annotator_entries": annotator_entries,
        "multi_annotator_docs": multi_annotator_docs,
        "n_mentions": mention_count,
        "duplicate_doc_ids": duplicate_doc_ids,
        "missing_doc_keys": missing_doc_keys,
        "mention_id_duplicates": mention_id_duplicates,
        "docs_missing_protected_person": docs_missing_protected_person,
        "protected_person_task_meta_mismatch": protected_person_mismatch,
        "related_mentions_count": related_mentions_count,
        "related_mentions_type_mismatch": related_mentions_type_mismatch,
        "entity_type_counts": entity_type_counts,
        "identifier_type_counts": identifier_type_counts,
        "confidential_status_counts": confidential_counts,
        "edit_type_counts": edit_type_counts,
        "problems": problems,
        "problem_examples": problem_examples,
    }


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------
def _validate_and_normalize_document(
    raw: Dict[str, Any],
    mapper: TabTypeMapper,
    seen_doc_ids: Set[str],
) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("TAB 文档必须是对象")
    missing = [key for key in TAB_REQUIRED_DOC_KEYS if key not in raw]
    if missing:
        raise ValueError("TAB 文档缺少字段 {}：{}".format(
            raw.get("doc_id"), ",".join(missing)))
    doc_id = raw["doc_id"]
    if doc_id in seen_doc_ids:
        raise ValueError("doc_id 重复：{}".format(doc_id))
    seen_doc_ids.add(doc_id)
    text = raw["text"]
    if not isinstance(text, str):
        raise ValueError("{} text 非字符串".format(doc_id))
    split = raw.get("dataset_type")
    if split not in TAB_SPLITS:
        raise ValueError("{} 非法 dataset_type：{}".format(doc_id, split))
    annotations = raw.get("annotations")
    if not isinstance(annotations, dict) or not annotations:
        raise ValueError("{} annotations 缺失或为空".format(doc_id))

    normalized_annotations: Dict[str, Any] = {}
    mentions: List[Dict[str, Any]] = []
    coreference_edges: List[Dict[str, Any]] = []
    unmapped_types: Set[str] = set()
    unmapped_mention_count = 0
    entity_type_counts: Dict[str, int] = {}
    identifier_type_counts: Dict[str, int] = {}
    confidential_counts: Dict[str, int] = {}
    dem_subtype_counts: Dict[str, int] = {}
    entity_groups: Dict[str, Dict[str, Any]] = {}
    seen_mention_ids: Set[str] = set()

    for annotator, ann in annotations.items():
        if not isinstance(ann, dict) or "entity_mentions" not in ann:
            raise ValueError("{} 标注 {} 缺少 entity_mentions".format(
                doc_id, annotator))
        raw_mentions = ann.get("entity_mentions")
        if not isinstance(raw_mentions, list):
            raise ValueError("{} {} entity_mentions 不是列表".format(
                doc_id, annotator))
        out_mentions: List[Dict[str, Any]] = []
        for raw_mention in raw_mentions:
            errors = check_mention(text, raw_mention, seen_mention_ids)
            if errors:
                raise ValueError("{} {} 标注错误：{}".format(
                    doc_id, annotator, "; ".join(errors)))
            # dict(raw_mention) 保留全部原始字段（含 related_mentions 等）
            mention = dict(raw_mention)
            mapping = mapper.map(
                str(mention["entity_type"]),
                str(mention["span_text"]),
                str(mention["identifier_type"]),
                str(mention["confidential_status"]))
            mention["annotator"] = annotator
            mention["doc_id"] = doc_id
            mention["internal_type"] = mapping["internal_type"]
            mention["mapping_status"] = mapping["mapping_status"]
            mention["mapping_note"] = mapping["mapping_note"]
            mention["dem_subtype"] = mapping["dem_subtype"]
            # 逐 mention 保留 TAB 标注；mask_required 只由 identifier_type 决定
            mention["mask_required"] = mapping["mask_required"]
            mention["is_direct"] = mapping["is_direct"]

            entity_type = str(mention["entity_type"])
            identifier_type = str(mention["identifier_type"])
            entity_type_counts[entity_type] = entity_type_counts.get(
                entity_type, 0) + 1
            identifier_type_counts[identifier_type] = (
                identifier_type_counts.get(identifier_type, 0) + 1)
            confidential = str(mention["confidential_status"])
            confidential_counts[confidential] = confidential_counts.get(
                confidential, 0) + 1
            if mapping["dem_subtype"]:
                subtype = str(mapping["dem_subtype"])
                dem_subtype_counts[subtype] = dem_subtype_counts.get(
                    subtype, 0) + 1
            if mapping["mapping_status"] == "unmapped":
                unmapped_types.add(entity_type)
                unmapped_mention_count += 1
            if "related_mentions" in mention:
                coreference_edges.append({
                    "doc_id": doc_id,
                    "annotator": annotator,
                    "entity_mention_id": mention["entity_mention_id"],
                    "entity_id": mention["entity_id"],
                    "related_mentions": copy.deepcopy(
                        mention["related_mentions"]),
                })
            group = entity_groups.get(mention["entity_id"])
            if group is None:
                group = {
                    "entity_id": mention["entity_id"],
                    "annotator": annotator,
                    "entity_types": [],
                    "identifier_types": [],
                    "confidential_statuses": [],
                    "mention_ids": [],
                    "mention_count": 0,
                }
                entity_groups[mention["entity_id"]] = group
            if entity_type not in group["entity_types"]:
                group["entity_types"].append(entity_type)
            if identifier_type not in group["identifier_types"]:
                group["identifier_types"].append(identifier_type)
            if confidential not in group["confidential_statuses"]:
                group["confidential_statuses"].append(confidential)
            group["mention_ids"].append(mention["entity_mention_id"])
            group["mention_count"] += 1
            out_mentions.append(mention)
            mentions.append(mention)
        normalized_annotation = dict(ann)
        normalized_annotation["entity_mentions"] = out_mentions
        normalized_annotations[annotator] = normalized_annotation

    task = raw.get("task")
    task_person = None
    if isinstance(task, str) and ":" in task:
        task_person = task.rsplit(":", 1)[1].strip()
    meta = raw.get("meta")
    meta_applicant = None
    if isinstance(meta, dict):
        meta_applicant = meta.get("applicant")
    task_meta_match: Optional[bool] = None
    if task_person is not None and meta_applicant is not None:
        task_meta_match = (task_person == meta_applicant)
    protected_person = {
        "from_task": task_person,
        "from_meta_applicant": meta_applicant,
        "match": task_meta_match,
    }
    known_keys = set(TAB_REQUIRED_DOC_KEYS)
    extra_document_fields = {
        key: copy.deepcopy(value) for key, value in raw.items()
        if key not in known_keys
    }
    doc = {
        "doc_id": doc_id,
        "corpus_version": TAB_VERSION,
        "source": TAB_SOURCE,
        "split": split,
        "text": text,
        "text_sha256": _sha256_text(text),
        "n_chars": len(text),
        "n_words": len(text.split()),
        "task": task,
        "meta": copy.deepcopy(meta),
        "protected_person": protected_person,
        "quality_checked": copy.deepcopy(raw.get("quality_checked")),
        "annotators": list(normalized_annotations.keys()),
        "n_annotators": len(normalized_annotations),
        "annotations": normalized_annotations,
        "mentions": mentions,
        "entities": entity_groups,
        "coreference_edges": coreference_edges,
        "unmapped_types": sorted(unmapped_types),
        "unmapped_mention_count": unmapped_mention_count,
        "entity_type_counts": entity_type_counts,
        "identifier_type_counts": identifier_type_counts,
        "confidential_status_counts": confidential_counts,
        "dem_subtype_counts": dem_subtype_counts,
        "extra_document_fields": extra_document_fields,
    }
    return doc


def _sha256_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_tab(path: str,
             split: Optional[str] = None,
             limit: Optional[int] = None,
             doc_ids: Optional[Iterable[str]] = None,
             type_map_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """只读加载 TAB JSON，转换为保留全部原始标注的内部结构。"""
    mapper = get_type_mapper(type_map_path)
    with open(path, "r", encoding="utf-8") as handle:
        raw_docs = json.load(handle)
    if not isinstance(raw_docs, list):
        raise ValueError("TAB 文件顶层必须是 JSON 列表")
    wanted = set(doc_ids) if doc_ids is not None else None
    seen_doc_ids: Set[str] = set()
    found_wanted: Set[str] = set()
    docs: List[Dict[str, Any]] = []
    for raw in raw_docs:
        if not isinstance(raw, dict):
            raise ValueError("TAB 文档必须是对象")
        doc_id = raw.get("doc_id")
        if wanted is not None and doc_id not in wanted:
            continue
        if split is not None and raw.get("dataset_type") != split:
            continue
        if wanted is not None:
            found_wanted.add(str(doc_id))
        docs.append(_validate_and_normalize_document(raw, mapper, seen_doc_ids))
        if limit is not None and len(docs) >= limit:
            break
    if wanted is not None:
        missing = sorted(wanted - found_wanted)
        if missing:
            raise ValueError("请求的 doc_id 不存在：{}".format(",".join(missing)))
    return docs


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) +
                 sorted_values[upper] * weight)


def _describe(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0,
                "p90": 0.0}
    ordered = sorted(float(v) for v in values)
    mean = sum(ordered) / len(ordered)
    return {
        "mean": mean,
        "median": _percentile(ordered, 0.5),
        "min": ordered[0],
        "max": ordered[-1],
        "p90": _percentile(ordered, 0.9),
    }


def _summarize_group(docs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    splits: Dict[str, int] = {}
    chars: List[int] = []
    words: List[int] = []
    annotator_dist: Dict[str, int] = {}
    mentions = 0
    multi_annotator_docs = 0
    entity_type_counts: Dict[str, int] = {}
    identifier_type_counts: Dict[str, int] = {}
    identifier_type_by_entity_type: Dict[str, Dict[str, int]] = {}
    confidential_counts: Dict[str, int] = {}
    edit_type_counts: Dict[str, int] = {}
    internal_type_counts: Dict[str, int] = {}
    dem_subtype_counts: Dict[str, int] = {}
    unmapped_types: Dict[str, int] = {}
    unmapped_by_identifier_type: Dict[str, Dict[str, int]] = {}
    protected_present = 0
    protected_mismatch = 0
    quality_true = 0
    quality_false = 0
    related_mentions_mentions = 0
    coreference_edges = 0
    mention_id_duplicate = 0
    docs_with_multiple_annotations = 0
    for doc in docs:
        splits[doc["split"]] = splits.get(doc["split"], 0) + 1
        chars.append(len(doc["text"]))
        words.append(len(doc["text"].split()))
        n_ann = len(doc["annotations"])
        key = str(n_ann)
        annotator_dist[key] = annotator_dist.get(key, 0) + 1
        if n_ann > 1:
            multi_annotator_docs += 1
            docs_with_multiple_annotations += 1
        if doc["protected_person"].get("from_task") or doc[
                "protected_person"].get("from_meta_applicant"):
            protected_present += 1
        if doc["protected_person"].get("match") is False:
            protected_mismatch += 1
        if doc.get("quality_checked"):
            quality_true += 1
        else:
            quality_false += 1
        coreference_edges += len(doc.get("coreference_edges", []))
        for mention in doc["mentions"]:
            mentions += 1
            entity_type = str(mention["entity_type"])
            identifier_type = str(mention["identifier_type"])
            entity_type_counts[entity_type] = entity_type_counts.get(
                entity_type, 0) + 1
            identifier_type_counts[identifier_type] = (
                identifier_type_counts.get(identifier_type, 0) + 1)
            by_type = identifier_type_by_entity_type.setdefault(
                entity_type, {})
            by_type[identifier_type] = by_type.get(identifier_type, 0) + 1
            confidential_counts[str(mention["confidential_status"])] = (
                confidential_counts.get(
                    str(mention["confidential_status"]), 0) + 1)
            edit_type_counts[str(mention["edit_type"])] = (
                edit_type_counts.get(str(mention["edit_type"]), 0) + 1)
            internal_type = mention.get("internal_type") or "UNMAPPED"
            internal_type_counts[internal_type] = (
                internal_type_counts.get(internal_type, 0) + 1)
            if mention.get("dem_subtype"):
                subtype = str(mention["dem_subtype"])
                dem_subtype_counts[subtype] = dem_subtype_counts.get(
                    subtype, 0) + 1
            if mention.get("mapping_status") == "unmapped":
                unmapped_type = str(mention["entity_type"])
                unmapped_types[unmapped_type] = unmapped_types.get(
                    unmapped_type, 0) + 1
                by_id = unmapped_by_identifier_type.setdefault(
                    unmapped_type, {})
                by_id[identifier_type] = by_id.get(identifier_type, 0) + 1
            if "related_mentions" in mention:
                related_mentions_mentions += 1
    return {
        "n_docs": len(docs),
        "documents_by_split": splits,
        "annotator_entries": sum(doc["n_annotators"] for doc in docs),
        "multi_annotator_docs": multi_annotator_docs,
        "docs_by_annotator_count": annotator_dist,
        "mentions": mentions,
        "mentions_per_doc_mean": mentions / len(docs) if docs else 0.0,
        "length_chars": _describe(chars),
        "length_words": _describe(words),
        "entity_type_counts": entity_type_counts,
        "identifier_type_counts": identifier_type_counts,
        "identifier_type_by_entity_type": identifier_type_by_entity_type,
        "confidential_status_counts": confidential_counts,
        "edit_type_counts": edit_type_counts,
        "mapped_internal_type_counts": internal_type_counts,
        "dem_subtype_counts": dem_subtype_counts,
        "unmapped_types": unmapped_types,
        "unmapped_by_identifier_type": unmapped_by_identifier_type,
        "docs_with_protected_person": protected_present,
        "protected_person_task_meta_mismatch": protected_mismatch,
        "quality_checked_true": quality_true,
        "quality_checked_false": quality_false,
        "mentions_with_related_mentions": related_mentions_mentions,
        "coreference_edges": coreference_edges,
        "docs_with_multiple_annotators": docs_with_multiple_annotations,
    }


def summarize(docs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    docs = list(docs)
    overall = _summarize_group(docs)
    by_split: Dict[str, Any] = {}
    for split in TAB_SPLITS:
        subset = [doc for doc in docs if doc.get("split") == split]
        if subset:
            by_split[split] = _summarize_group(subset)
    overall["by_split"] = by_split
    return overall
