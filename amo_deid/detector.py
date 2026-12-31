"""冻结检测器（词典型代理实现）。

真实实验中检测器应替换为经审计的 NER 模型或 API；本原型使用确定性规则 +
词表，保证：CPU 可运行、可复现、零 API 成本，且**检测输出可在方法间冻结共享**
（受控策略轨道的前提）。检测器不得使用金标准实体。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import lexicon
from .config import PolicyConfig
from .schema import DETECTOR_VERSION, DocumentState, SensitiveEntity
from .spans import anchor_context

MONTH_ALTERNATION = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December"
)

MONTH_ABBR = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"

PATTERNS: List[Tuple[str, re.Pattern, int]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]{2,}"), 0),
    ("URL", re.compile(r"https?://[^\s<>\"']+"), 0),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0),
    ("PHONE", re.compile(r"(?<![\d-])(?:\(\d{3}\)\s?|\d{3}[-.])\d{3}[-.]\d{4}\b"), 0),
    ("MRN", re.compile(r"\b(MRN[:\s#-]*[A-Z]{0,3}\d{5,8}(?:-[A-Z0-9]{1,4})?)\b"), 1),
    ("ZIP", re.compile(r"\bZIP[:\s]*(\d{5})(?:-\d{4})?\b"), 1),
    ("DATE", re.compile(
        r"\b(?:{})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{4}}\b".format(
            MONTH_ALTERNATION)), 0),
    ("DATE", re.compile(
        r"\b(?:{})[a-z]*\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{4}}\b".format(
            MONTH_ABBR)), 0),
    ("DATE", re.compile(
        r"\bthe\s+\d{{1,2}}(?:st|nd|rd|th)?\s+of\s+(?:{})[a-z]*\.?,?\s*\d{{4}}\b".format(
            MONTH_ALTERNATION)), 0),
    ("DATE", re.compile(
        r"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{})[a-z]*\.?,?\s*\d{{2,4}}\b".format(
            MONTH_ABBR)), 0),
    ("DATE", re.compile(r"\b(?:{})\s+\d{{4}}\b".format(MONTH_ALTERNATION)), 0),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"), 0),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/\d{2}\b"), 0),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), 0),
    ("ADDRESS", re.compile(
        r"\b\d{1,5}\s+[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}\s+"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Boulevard|Blvd|Drive|Dr)\b"), 0),
    ("AGE", re.compile(r"\b\d{1,3}-year-old\b"), 0),
    ("AGE", re.compile(r"\b\d{1,3}\s?(?:y/o|yo)\b"), 0),
    ("OCCUPATION", re.compile(
        r"(?:works as|employed as|occupation[:\s]+)\s*(?:an?\s+)?"
        r"([a-z][a-z-]*(?:\s+[a-z][a-z-]*){0,4})", re.IGNORECASE), 1),
]

# 职业短语容易被过度扩写，遇到这些连接词即截断
OCCUPATION_STOPWORDS = (" and ", " living", " who ", " with ", " at ", ",")

# 姓名实体不应吞并这些常见词（避免 "Hoffmann and" 之类越界）
NAME_STOPWORDS = {
    "and", "asked", "said", "reported", "was", "were", "with", "who", "the",
    "at", "on", "in", "for", "to", "of", "from", "by", "is", "has", "had",
}

# 重叠时的类型优先级（数值越小越优先）
TYPE_PRIORITY: Dict[str, int] = {
    "EMAIL": 0, "URL": 1, "SSN": 2, "PHONE": 3, "MRN": 4, "ZIP": 5,
    "ADDRESS": 6, "DATE": 7, "HOSPITAL": 8, "ORGANIZATION": 8, "NAME": 9,
    "AGE": 10, "OCCUPATION": 11, "DEMOGRAPHIC": 11,
    "GEOGRAPHIC_LOCATION": 12,
}


@dataclass
class Detection:
    type: str
    text: str
    start: int
    end: int
    confidence: float = 0.8

    def to_dict(self) -> Dict[str, object]:
        return {
            "type": self.type,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "Detection":
        return cls(
            type=str(payload["type"]),
            text=str(payload["text"]),
            start=int(payload["start"]),
            end=int(payload["end"]),
            confidence=float(payload.get("confidence", 0.8)),
        )


class RuleDetector:
    """确定性词典型检测器。"""

    def __init__(self, detect_quasi: bool = True) -> None:
        self.detect_quasi = detect_quasi
        self._name_first = set(name.lower() for name in lexicon.FIRST_NAMES)
        self._name_last = set(name.lower() for name in lexicon.LAST_NAMES)
        self._cities = set(city.lower() for city in lexicon.CITY_POOL)
        first_alt = "|".join(sorted(
            (re.escape(name) for name in lexicon.ALL_FIRST_NAMES),
            key=len, reverse=True))
        last_alt = "|".join(sorted(
            (re.escape(name) for name in lexicon.ALL_LAST_NAMES),
            key=len, reverse=True))
        self._full_name = re.compile(
            r"(?<![\w'’])(?:{})(?:\s+[A-Z]\.)?\s+(?:{})(?![\w'’])".format(
                first_alt, last_alt), re.UNICODE)
        name_token = r"[^\W\d_][\w'’\-]{0,23}"
        self._title_name = re.compile(
            r"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s+({}(?:\s+[A-Z]\.)?"
            r"(?:\s+{})?)".format(name_token, name_token), re.UNICODE)

    # -- 内部 ---------------------------------------------------------------
    def _pattern_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for entity_type, pattern, group in PATTERNS:
            for match in pattern.finditer(text):
                start, end = (
                    match.start(group), match.end(group)) if group else (
                    match.start(), match.end())
                if text[start:end].strip() == "":
                    continue
                if entity_type == "OCCUPATION":
                    end = self._trim_occupation(text, start, end)
                found.append(Detection(entity_type, text[start:end], start, end,
                                       confidence=0.85))
        return found

    @staticmethod
    def _trim_occupation(text: str, start: int, end: int) -> int:
        snippet = text[start:end].lower()
        cut = len(snippet)
        for token in OCCUPATION_STOPWORDS:
            index = snippet.find(token)
            if index > 0:
                cut = min(cut, index)
        return start + max(1, cut)

    def _name_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        # 1) 标题式：Dr. Novak / Ms. Anna Novak（姓名边界严格化，见 _clean_name）
        for match in self._title_name.finditer(text):
            start, end = self._clean_name(text, match.start(1), match.end(1))
            if start is None:
                continue
            found.append(Detection("NAME", text[start:end], start, end, 0.8))
        # 2) 词表内 "First [Middle] Last" 组合（支持 Unicode 与撇号）
        for match in self._full_name.finditer(text):
            start, end = self._clean_name(text, match.start(), match.end())
            if start is None:
                continue
            found.append(Detection("NAME", text[start:end], start, end, 0.9))
        return found

    @staticmethod
    def _clean_name(text: str, start: int, end: int):
        """裁掉尾随标点与误吞的小写词，避免实体越界到临床文本。"""
        span = text[start:end]
        # 逐词丢弃：小写起始词、连接词等不应属于姓名
        tokens = span.split()
        kept: List[str] = []
        for token in tokens:
            core = token.strip(".,;:'\"-")
            if not core:
                continue
            if not core[0].isupper():
                break
            if core.lower() in NAME_STOPWORDS:
                break
            kept.append(token)
        if not kept:
            return None, None
        span = " ".join(kept).rstrip(".,;:'\"-")
        if not span:
            return None, None
        return start, start + len(span)

    def _institution_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for match in lexicon.INSTITUTION_PATTERN.finditer(text):
            start, end = match.start(1), match.end(1)
            found.append(Detection("HOSPITAL", text[start:end], start, end, 0.8))
        return found

    def _location_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for match in re.finditer(r"\b([A-Z][a-z]{2,15})\b", text):
            if match.group(1).lower() in self._cities:
                start, end = match.start(1), match.end(1)
                found.append(Detection(
                    "GEOGRAPHIC_LOCATION", text[start:end], start, end, 0.6))
        return found

    @staticmethod
    def _resolve_overlaps(detections: Sequence[Detection]) -> List[Detection]:
        ordered = sorted(
            detections,
            key=lambda d: (TYPE_PRIORITY.get(d.type, 99), d.start,
                           -(d.end - d.start)))
        accepted: List[Detection] = []
        for candidate in ordered:
            if any(
                candidate.start < existing.end
                and candidate.end > existing.start
                for existing in accepted
            ):
                continue
            accepted.append(candidate)
        accepted.sort(key=lambda d: (d.start, d.end))
        return accepted

    # -- 对外 ---------------------------------------------------------------
    def detect(self, text: str) -> List[Detection]:
        detections = self._pattern_matches(text)
        detections.extend(self._name_matches(text))
        detections.extend(self._institution_matches(text))
        if self.detect_quasi:
            detections.extend(self._location_matches(text))
        return self._resolve_overlaps(detections)


def build_state(
    doc_id: str,
    text: str,
    detections: Sequence[Detection],
    config: Optional[PolicyConfig] = None,
    metadata: Optional[Dict[str, object]] = None,
) -> DocumentState:
    config = config or PolicyConfig()
    entities: List[SensitiveEntity] = []
    for index, detection in enumerate(detections):
        left, right = anchor_context(text, detection.start, detection.end)
        entities.append(SensitiveEntity(
            entity_id="{}_e{:03d}".format(doc_id, index),
            type=detection.type,
            text=detection.text,
            start=detection.start,
            end=detection.end,
            source="detector",
            confidence=detection.confidence,
            risk_class=config.risk_class_of(detection.type),
            left_anchor=left,
            right_anchor=right,
        ))
    return DocumentState(
        doc_id=doc_id, text=text, entities=entities,
        metadata=dict(metadata or {}))


def freeze_detections(
    documents: Iterable[Tuple[str, str]], detector: Optional[RuleDetector] = None
) -> Dict[str, List[Dict[str, object]]]:
    """对一批文档一次性运行检测，结果冻结后供所有方法共享。"""
    detector = detector or RuleDetector()
    frozen: Dict[str, List[Dict[str, object]]] = {}
    for doc_id, text in documents:
        frozen[doc_id] = [d.to_dict() for d in detector.detect(text)]
    return frozen


def save_frozen(frozen: Dict[str, List[Dict[str, object]]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for doc_id in sorted(frozen):
            handle.write(json.dumps(
                {"doc_id": doc_id, "detector_version": DETECTOR_VERSION,
                 "detections": frozen[doc_id]}, ensure_ascii=False) + "\n")


def load_frozen(path: str) -> Dict[str, List[Detection]]:
    frozen: Dict[str, List[Detection]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            frozen[record["doc_id"]] = [
                Detection.from_dict(item) for item in record["detections"]]
    return frozen
