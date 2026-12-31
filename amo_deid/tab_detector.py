"""TAB 规则基线检测器 A（确定性、零 API、可复现）。

仅使用通用正则/词表：邮箱、URL、SSN、电话、ECHR 案件号、日期、地址、
称谓+姓名、机构后缀、国家/城市名、年龄与族群形容词。**不读取任何 TAB 标注**，
不在 TAB 上按结果调参；输出仅用于共享冻结检测输入。
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from .detector import Detection, RuleDetector

TAB_RULE_DETECTOR_VERSION = "tab-rule-detector-v1"

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

COUNTRY_NAMES = [
    "Turkey", "Türkiye", "Poland", "United Kingdom", "Germany", "France",
    "Sweden", "Denmark", "Switzerland", "Austria", "Ireland", "Iran",
    "Cyprus", "Greece", "Italy", "Spain", "Netherlands", "Belgium",
    "Norway", "Finland", "Russia", "Ukraine", "Romania", "Bulgaria",
    "Hungary", "Czech Republic", "Slovakia", "Slovenia", "Croatia",
    "Serbia", "Bosnia and Herzegovina", "Albania", "Moldova", "Georgia",
    "Armenia", "Azerbaijan", "Lithuania", "Latvia", "Estonia", "Portugal",
    "Luxembourg", "Malta", "Iceland", "Montenegro", "North Macedonia",
    "Kosovo", "Belarus", "Liechtenstein", "San Marino", "Monaco",
    "Andorra", "United States", "Canada", "Australia", "Iraq", "Syria",
    "Lebanon", "Israel", "Palestine", "Egypt", "Morocco", "Algeria",
    "Tunisia", "Libya", "Jordan", "Saudi Arabia", "Afghanistan",
    "Pakistan", "India", "Bangladesh", "Sri Lanka", "Nepal", "China",
    "Japan", "South Korea", "Vietnam", "Philippines", "Indonesia",
    "Malaysia", "Thailand", "Kazakhstan", "Uzbekistan", "Kyrgyzstan",
    "Tajikistan", "Turkmenistan", "Mongolia", "Nigeria", "Ghana", "Kenya",
    "Ethiopia", "Eritrea", "Somalia", "Sudan", "South Africa",
]

CITY_NAMES = [
    "Istanbul", "Ankara", "Izmir", "Warsaw", "Kraków", "Gdańsk", "London",
    "Strasbourg", "Dublin", "Berlin", "Paris", "Stockholm", "Copenhagen",
    "Geneva", "Nicosia", "Rome", "Madrid", "Vienna", "Brussels",
    "Amsterdam", "Oslo", "Helsinki", "Athens", "Lisbon", "Budapest",
    "Bucharest", "Sofia", "Prague", "Moscow", "Kyiv", "Zurich",
]

NATIONALITY_ADJECTIVES = [
    "Polish", "Turkish", "Kurdish", "British", "Irish", "American",
    "German", "French", "Italian", "Spanish", "Swedish", "Danish",
    "Norwegian", "Finnish", "Dutch", "Belgian", "Austrian", "Swiss",
    "Greek", "Portuguese", "Russian", "Ukrainian", "Georgian", "Armenian",
    "Azerbaijani", "Iranian", "Iraqi", "Syrian", "Lebanese", "Jordanian",
    "Egyptian", "Moroccan", "Algerian", "Tunisian", "Libyan", "Sudanese",
    "Ethiopian", "Eritrean", "Somali", "Nigerian", "Ghanaian", "Kenyan",
    "Indian", "Pakistani", "Bangladeshi", "Sri Lankan", "Nepalese",
    "Chinese", "Japanese", "Korean", "Vietnamese", "Filipino",
    "Indonesian", "Malaysian", "Thai", "Afghan", "Uzbek", "Tajik",
    "Kazakh", "Kyrgyz", "Turkmen", "Moldovan", "Romanian", "Bulgarian",
    "Serbian", "Croatian", "Bosnian", "Macedonian", "Albanian", "Kosovar",
    "Slovenian", "Slovak", "Czech", "Hungarian", "Lithuanian", "Latvian",
    "Estonian", "Belarusian", "Mongolian", "Chechen", "Roma", "Romani",
    "Gypsy", "Gypsies", "Jewish", "Arab", "African", "Asian", "European",
    "Muslim", "Christian", "English", "Arabic",
]

ORG_SUFFIXES = (
    "Court|Commission|Committee|Council|Parliament|Government|Ministry|"
    "Republic|Party|Union|Association|Foundation|University|College|School|"
    "Institute|Office|Agency|Board|Bank|Company|Corporation|Police|Army|"
    "Navy|Air Force|Authority|Department|Tribunal|Chamber|Federation|"
    "Confederation|Alliance|Movement|Organisation|Organization|Society|"
    "Club|Church|Mosque|Synagogue|Prison|Hospital|Clinic"
)

TAB_PATTERNS: List[Tuple[str, re.Pattern, int]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]{2,}"), 0),
    ("URL", re.compile(r"https?://[^\s<>\"']+"), 0),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0),
    ("PHONE", re.compile(
        r"(?<![\d-])(?:\(\d{3}\)\s?|\d{3}[-.])\d{3}[-.]\d{4}\b"), 0),
    ("PHONE", re.compile(
        r"\+\d{1,3}[\s-]\d{2,4}[\s-]\d{3,4}[\s-]\d{3,4}\b"), 0),
    ("DATE", re.compile(
        r"\b(?:{})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b".format(
            MONTHS)), 0),
    ("DATE", re.compile(
        r"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{})\s+\d{{4}}\b".format(
            MONTHS)), 0),
    ("DATE", re.compile(
        r"\b(?:{})\s+\d{{4}}\b".format(MONTHS)), 0),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), 0),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"), 0),
    ("ID_NUMBER", re.compile(
        r"\b\d{1,5}/\d{2,4}(?:/\d{2,4})*\b"), 0),
    ("ADDRESS", re.compile(
        r"\b\d{1,5}[A-Za-z]?\s+[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,4}\s+"
        r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Lane|Ln\.?|Boulevard|"
        r"Blvd\.?|Drive|Dr\.?)\b"), 0),
    ("AGE", re.compile(r"\b\d{1,3}[\s-]*(?:years?|yrs?)[\s-]*old\b",
                       re.IGNORECASE), 0),
    ("AGE", re.compile(r"\baged?\s+\d{1,3}\b", re.IGNORECASE), 0),
]

TITLE_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Professor|Judge|Justice|President|"
    r"Minister|Sir|Dame|Lord|Lady)\.?\s+[A-Z][\w'’\-]+"
    r"(?:\s+(?:[A-Z]\.|[A-Z][\w'’\-]+)){0,2}",
    re.UNICODE)

ORG_RE = re.compile(
    r"\b(?:[A-Z][\w'’\-]*\s+(?:(?:of|the|for|and|de|du|la|des|le|van|von)\s+)?){{0,5}}"
    r"(?:{})"
    r"(?:\s+of\s+(?:[A-Z][\w'’\-]*)(?:\s+[A-Z][\w'’\-]*){0,3})?\b".replace(
        "{0,3}", "{{0,3}}").format(ORG_SUFFIXES),
    re.UNICODE)
# 注：末尾的 {{0,3}} 经 format 还原为正则量词 {0,3}

COUNTRY_RE = re.compile(
    r"\b(?:{})\b".format(
        "|".join(re.escape(name) for name in sorted(
            COUNTRY_NAMES, key=len, reverse=True))),
    re.UNICODE)
CITY_RE = re.compile(
    r"\b(?:{})\b".format(
        "|".join(re.escape(name) for name in sorted(
            CITY_NAMES, key=len, reverse=True))),
    re.UNICODE)
NATIONALITY_RE = re.compile(
    r"\b(?:{})\b".format(
        "|".join(re.escape(name) for name in sorted(
            NATIONALITY_ADJECTIVES, key=len, reverse=True))),
    re.UNICODE)

_PRIORITY: Dict[str, int] = {
    "EMAIL": 0, "URL": 1, "SSN": 2, "PHONE": 3, "DATE": 4, "ID_NUMBER": 5,
    "ADDRESS": 6, "ORGANIZATION": 7, "NAME": 8, "AGE": 9,
    "DEMOGRAPHIC": 10, "GEOGRAPHIC_LOCATION": 11,
}

# 组织/姓名模式可能吞掉的前置功能词或后置常见词
_ORG_LEADING_TRIM = {
    "the", "a", "an", "in", "on", "at", "by", "for", "of", "to", "from",
    "with", "under", "article", "section", "according", "however",
    "therefore", "moreover", "furthermore", "consequently", "meanwhile",
}


def _trim_span(text: str, start: int, end: int,
               leading_words: Sequence[str] = ()) -> Tuple[int, int]:
    span = text[start:end]
    changed = True
    while changed and span:
        changed = False
        for word in leading_words:
            pattern = re.compile(r"^\s*{}\b\.?\s*".format(re.escape(word)),
                                 re.IGNORECASE)
            match = pattern.match(span)
            if match:
                start += match.end()
                span = text[start:end]
                changed = True
                break
    while span and span[-1] in " \t\r\n,.;:":
        end -= 1
        span = text[start:end]
    return start, end


class TabRuleDetector:
    """TAB 规则基线 A。"""

    version = TAB_RULE_DETECTOR_VERSION

    def __init__(self) -> None:
        pass

    def _pattern_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for entity_type, pattern, group in TAB_PATTERNS:
            for match in pattern.finditer(text):
                start, end = (
                    match.start(group), match.end(group)) if group else (
                    match.start(), match.end())
                if start >= end or text[start:end].strip() == "":
                    continue
                found.append(Detection(
                    entity_type, text[start:end], start, end, 0.85))
        return found

    def _name_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for match in TITLE_RE.finditer(text):
            start, end = match.start(), match.end()
            start, end = _trim_span(text, start, end)
            if end > start:
                found.append(Detection(
                    "NAME", text[start:end], start, end, 0.8))
        return found

    def _organization_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for match in ORG_RE.finditer(text):
            start, end = _trim_span(
                text, match.start(), match.end(), tuple(_ORG_LEADING_TRIM))
            if end > start:
                found.append(Detection(
                    "ORGANIZATION", text[start:end], start, end, 0.7))
        return found

    def _location_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for regex in (COUNTRY_RE, CITY_RE):
            for match in regex.finditer(text):
                start, end = match.start(), match.end()
                found.append(Detection(
                    "GEOGRAPHIC_LOCATION", text[start:end], start, end, 0.6))
        return found

    def _demographic_matches(self, text: str) -> List[Detection]:
        found: List[Detection] = []
        for match in NATIONALITY_RE.finditer(text):
            start, end = match.start(), match.end()
            found.append(Detection(
                "DEMOGRAPHIC", text[start:end], start, end, 0.5))
        return found

    @staticmethod
    def _resolve_overlaps(detections: Sequence[Detection]) -> List[Detection]:
        ordered = sorted(
            detections,
            key=lambda d: (_PRIORITY.get(d.type, 99), d.start,
                           -(d.end - d.start)))
        accepted: List[Detection] = []
        for candidate in ordered:
            if any(candidate.start < existing.end and
                   candidate.end > existing.start for existing in accepted):
                continue
            accepted.append(candidate)
        accepted.sort(key=lambda d: (d.start, d.end))
        return accepted

    def detect(self, text: str) -> List[Detection]:
        if not isinstance(text, str):
            raise ValueError("text 必须是字符串")
        if not text:
            return []
        detections = self._pattern_matches(text)
        detections.extend(self._name_matches(text))
        detections.extend(self._organization_matches(text))
        detections.extend(self._location_matches(text))
        detections.extend(self._demographic_matches(text))
        resolved = self._resolve_overlaps(detections)
        for item in resolved:
            item.text = text[item.start:item.end]
        return resolved


def detections_to_masked_spans(
    detections: Sequence[Detection]) -> List[Tuple[int, int]]:
    return [(det.start, det.end) for det in detections]


def freeze_tab_detections(detector: TabRuleDetector,
                          documents: Sequence[Tuple[str, str]]
                          ) -> Dict[str, List[Dict[str, object]]]:
    frozen: Dict[str, List[Dict[str, object]]] = {}
    for doc_id, text in documents:
        frozen[doc_id] = [d.to_dict() for d in detector.detect(text)]
    return frozen
