"""真实 NER 适配层：把冻结的英文临床 NER / IE 模型接到内部 schema。

设计约束：
- 模块顶层不导入 torch/transformers，主测试链仍为零第三方依赖；
- 模型只在首次使用时懒加载，且全部为推理模式（不训练、不调阈值）；
- 长文本按 token 窗口切分，偏移一律回映到原始字符坐标，再统一合并。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# 脱敏模型（obi/deid_roberta_i2b2，BIOUL）标签 -> 内部类型
DEID_LABEL_MAP: Dict[str, Dict[str, str]] = {
    "PATIENT": {"internal": "NAME", "note": ""},
    "STAFF": {"internal": "NAME", "note": "临床人员姓名，与患者姓名同为直接标识符"},
    "HOSP": {"internal": "HOSPITAL", "note": ""},
    "PATORG": {"internal": "HOSPITAL", "note": "患者所属机构，按机构处理"},
    "LOC": {"internal": "GEOGRAPHIC_LOCATION", "note": "地点，L2 内按准标识符处理"},
    "DATE": {"internal": "DATE", "note": ""},
    "AGE": {"internal": "AGE", "note": ""},
    "PHONE": {"internal": "PHONE", "note": ""},
    "EMAIL": {"internal": "EMAIL", "note": ""},
    "ID": {"internal": "ID_NUMBER", "note": ""},
    "OTHERPHI": {"internal": "ID_NUMBER", "note": "其他 PHI 并入 ID_NUMBER，类型信息损失"},
}

# IE 模型（d4data/biomedical-ner-all）标签 -> 临床类别（只保留临床相关类别）
IE_LABEL_MAP: Dict[str, str] = {
    "Disease_disorder": "CONDITION",
    "Sign_symptom": "SYMPTOM",
    "Medication": "MEDICATION",
    "Lab_value": "LAB",
    "Diagnostic_procedure": "PROCEDURE",
    "Therapeutic_procedure": "PROCEDURE",
    "Clinical_event": "PROCEDURE",
    "Activity": "PROCEDURE",
    "Age": "AGE",
    "Sex": "SEX",
    "Dosage": "DOSAGE",
    "Duration": "DURATION",
    "Frequency": "FREQUENCY",
    "Severity": "SEVERITY",
    "History": "HISTORY",
    "Family_history": "HISTORY",
    "Occupation": "OCCUPATION",
    "Nonbiological_location": "LOCATION",
    "Biological_structure": "ANATOMY",
    "Outcome": "OUTCOME",
}

IE_UNMAPPED_IGNORED = (
    "Color", "Texture", "Shape", "Mass", "Volume", "Weight", "Height",
    "Distance", "Area", "Time", "Date", "Subject", "Coreference",
    "Detailed_description", "Biological_attribute", "Qualitative_concept",
    "Quantitative_concept", "Other_entity", "Other_event",
    "Personal_background", "Administration",
)


def model_fingerprint(model_dir: str) -> str:
    """返回权重文件 sha256 前 16 位，用于冻结记录与 run 元数据。"""
    import hashlib
    import os
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            return digest.hexdigest()[:16]
    return "nohash"


def map_deid_label(label: str) -> Optional[Dict[str, str]]:
    """BIOUL 标签 -> 内部类型；O 与未知标签返回 None。"""
    if not label or label == "O":
        return None
    if "-" in label:
        prefix, entity = label.split("-", 1)
        if prefix not in ("B", "I", "L", "U"):
            return None
    else:
        entity = label
    entry = DEID_LABEL_MAP.get(entity)
    if entry is None:
        return None
    return {"entity": entity, "internal": entry["internal"],
            "note": entry["note"]}


INTERNAL_IE_CATEGORIES = {
    "CONDITION", "SYMPTOM", "MEDICATION", "LAB", "PROCEDURE", "VITAL",
    "DOSAGE", "DURATION", "FREQUENCY", "SEVERITY", "HISTORY", "SEX",
    "OCCUPATION", "LOCATION", "ANATOMY", "OUTCOME", "AGE",
}


def map_ie_label(label: str) -> Optional[str]:
    if not label or label == "O":
        return None
    entity = label.split("-", 1)[1] if "-" in label else label
    if entity in INTERNAL_IE_CATEGORIES:
        return entity
    return IE_LABEL_MAP.get(entity)


def merge_spans(spans: Sequence[Dict[str, Any]],
                text_length: Optional[int] = None
                ) -> List[Dict[str, Any]]:
    """合并跨窗/重叠片段：同类型相邻或重叠合并，异类重叠保留更长者。

    spans 元素：{"start","end","type","score"}，返回按 start 排序的列表。
    """
    cleaned = []
    for span in spans:
        start = int(span["start"])
        end = int(span["end"])
        if end <= start:
            continue
        if text_length is not None and (start < 0 or end > text_length):
            continue
        cleaned.append({"start": start, "end": end,
                        "type": span["type"],
                        "score": float(span.get("score", 0.0)),
                        "note": span.get("note", "")})
    cleaned.sort(key=lambda s: (s["start"], -(s["end"] - s["start"]),
                                s["type"]))

    merged: List[Dict[str, Any]] = []
    for span in cleaned:
        if merged:
            last = merged[-1]
            same_type = last["type"] == span["type"]
            touching = span["start"] <= last["end"]
            if same_type and touching:
                last["end"] = max(last["end"], span["end"])
                last["score"] = max(last["score"], span["score"])
                continue
            if (not same_type) and span["start"] < last["end"]:
                # 异类重叠：保留覆盖更长者，等长时保留分数更高者
                last_len = last["end"] - last["start"]
                span_len = span["end"] - span["start"]
                if span_len > last_len or (
                        span_len == last_len and span["score"] > last["score"]):
                    merged[-1] = span
                continue
        merged.append(dict(span))
    return merged


def _windows(offsets: List[Tuple[int, int]], window: int,
             stride: int) -> List[Tuple[int, int]]:
    """按 token 索引生成 (begin, end) 窗口，保证覆盖全文。"""
    if len(offsets) <= window:
        return [(0, len(offsets))]
    windows = []
    begin = 0
    while begin < len(offsets):
        end = min(begin + window, len(offsets))
        windows.append((begin, end))
        if end == len(offsets):
            break
        begin = max(end - stride, begin + 1)
    return windows


class NERDeidDetector:
    """真实 NER 脱敏检测器（冻结权重，仅推理）。"""

    version = "ner-deid-obi-i2b2-v1"

    def __init__(self, model_dir: str, window: int = 448, stride: int = 64,
                 batch_size: int = 8, min_score: float = 0.0) -> None:
        self.model_dir = model_dir
        self.window = window
        self.stride = stride
        self.batch_size = batch_size
        self.min_score = min_score
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (AutoModelForTokenClassification,
                                  AutoTokenizer)
        torch.set_num_threads(min(8, torch.get_num_threads()))
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, use_fast=True, local_files_only=True)
        self._model = AutoModelForTokenClassification.from_pretrained(
            self.model_dir, local_files_only=True)
        self._model.eval()

    def detect(self, text: str) -> List[Any]:
        from .detector import Detection
        self._load()
        encoding = self._tokenizer(text, return_offsets_mapping=True,
                                   add_special_tokens=False, truncation=False)
        offsets = [(int(a), int(b)) for a, b in encoding["offset_mapping"]]
        input_ids = encoding["input_ids"]
        if not offsets:
            return []
        spans: List[Dict[str, Any]] = []
        windows = _windows(offsets, self.window, self.stride)
        for begin, end in windows:
            chunk_ids = input_ids[begin:end]
            inputs = {"input_ids": self._torch.tensor([chunk_ids]),
                      "attention_mask": self._torch.tensor(
                          [[1] * len(chunk_ids)])}
            with self._torch.no_grad():
                logits = self._model(**inputs).logits[0]
                probs = self._torch.softmax(logits, dim=-1)
                scores, preds = probs.max(dim=-1)
            labels = [self._model.config.id2label[int(i)] for i in preds]
            current: Optional[Dict[str, Any]] = None
            for index, label in enumerate(labels):
                mapped = map_deid_label(label)
                if mapped is None:
                    if current:
                        spans.append(current)
                        current = None
                    continue
                char_start, char_end = offsets[begin + index]
                score = float(scores[index])
                if score < self.min_score:
                    continue
                if (current and current["type"] == mapped["internal"]
                        and char_start <= current["end"] + 1):
                    current["end"] = max(current["end"], char_end)
                    current["score"] = max(current["score"], score)
                else:
                    if current:
                        spans.append(current)
                    current = {"start": char_start, "end": char_end,
                               "type": mapped["internal"], "score": score,
                               "note": mapped["note"]}
            if current:
                spans.append(current)
        merged = merge_spans(spans, text_length=len(text))
        detections = []
        for span in merged:
            surface = text[span["start"]:span["end"]]
            left = len(surface) - len(surface.lstrip())
            right = len(surface.rstrip())
            start = span["start"] + left
            end = span["start"] + right
            if end <= start:
                continue
            detections.append(Detection(
                span["type"], text[start:end], start, end,
                confidence=round(min(span["score"], 0.99), 4)))
        return detections


class ClinicalIEExtractor:
    """真实临床信息抽取器（冻结权重，仅推理）。"""

    version = "ner-ie-d4data-v1"

    def __init__(self, model_dir: str, window: int = 448, stride: int = 64,
                 batch_size: int = 8, min_score: float = 0.30,
                 decoding: str = "loose") -> None:
        self.model_dir = model_dir
        self.window = window
        self.stride = stride
        self.batch_size = batch_size
        self.min_score = min_score
        self.decoding = decoding
        self.orphan_labels = 0
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (AutoModelForTokenClassification,
                                  AutoTokenizer)
        torch.set_num_threads(min(8, torch.get_num_threads()))
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, use_fast=True, local_files_only=True)
        self._model = AutoModelForTokenClassification.from_pretrained(
            self.model_dir, local_files_only=True)
        self._model.eval()

    def extract(self, text: str) -> List[Dict[str, Any]]:
        self._load()
        encoding = self._tokenizer(text, return_offsets_mapping=True,
                                   add_special_tokens=False, truncation=False)
        offsets = [(int(a), int(b)) for a, b in encoding["offset_mapping"]]
        input_ids = encoding["input_ids"]
        if not offsets:
            return []
        spans: List[Dict[str, Any]] = []
        for begin, end in _windows(offsets, self.window, self.stride):
            chunk_ids = input_ids[begin:end]
            inputs = {"input_ids": self._torch.tensor([chunk_ids]),
                      "attention_mask": self._torch.tensor(
                          [[1] * len(chunk_ids)])}
            with self._torch.no_grad():
                logits = self._model(**inputs).logits[0]
                probs = self._torch.softmax(logits, dim=-1)
                scores, preds = probs.max(dim=-1)
            labels = [self._model.config.id2label[int(i)] for i in preds]
            current: Optional[Dict[str, Any]] = None
            for index, label in enumerate(labels):
                category = map_ie_label(label)
                prefix = label.split("-", 1)[0] if "-" in label else "B"
                char_start, char_end = offsets[begin + index]
                score = float(scores[index])
                if category is None or score < self.min_score:
                    if current:
                        spans.append(current)
                        current = None
                    continue
                if self.decoding == "strict":
                    if prefix in ("B", "U"):
                        if current:
                            spans.append(current)
                        current = {"start": char_start, "end": char_end,
                                   "type": category, "score": score}
                    elif prefix == "I":
                        if current and current["type"] == category:
                            current["end"] = max(current["end"], char_end)
                            current["score"] = max(current["score"], score)
                        else:
                            self.orphan_labels += 1
                            current = None
                    elif prefix == "L":
                        if current and current["type"] == category:
                            current["end"] = max(current["end"], char_end)
                            spans.append(current)
                        current = None
                    else:
                        current = None
                else:
                    # loose：任意非 O 标签都按类型聚合，缺失 B- 的孤立 I-/L- 视为新片段起点
                    if current and current["type"] == category:
                        current["end"] = max(current["end"], char_end)
                        current["score"] = max(current["score"], score)
                    else:
                        if current:
                            if prefix in ("I", "L"):
                                self.orphan_labels += 1
                            spans.append(current)
                        current = {"start": char_start, "end": char_end,
                                   "type": category, "score": score}
                    if prefix in ("L", "U"):
                        if current:
                            spans.append(current)
                        current = None
            if current:
                spans.append(current)
        merged = merge_spans(spans, text_length=len(text))
        return [{"type": span["type"],
                 "text": text[span["start"]:span["end"]],
                 "start": span["start"], "end": span["end"],
                 "confidence": round(min(span["score"], 0.99), 4)}
                for span in merged]
