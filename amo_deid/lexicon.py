"""词典与替代表：姓名/机构/地名词表、临床概念表、泛化与语义替换表。

说明：本文件中的姓名与机构词表仅用于**全合成**开发语料和词典型代理检测器，
不包含任何真实患者信息。真实场景应替换为经审计的 NER 模型。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 姓名（合成）
# ---------------------------------------------------------------------------
FIRST_NAMES: List[str] = [
    "Anna", "Marcus", "Priya", "Daniel", "Elena", "Tobias", "Mei", "Sofia",
    "Rashid", "Clara", "Victor", "Amara", "Jonas", "Leila", "Peter",
    "Nadia", "Owen", "Ingrid", "Hugo", "Yara", "Felix", "Tessa", "Ravi",
    "Marta", "Colin", "Bianca", "Oskar", "Hana", "Diego", "Ruth",
    "Kwame", "Lena", "Sanjay", "Alice", "Bruno", "Chiara", "Emeka", "Freya",
]

LAST_NAMES: List[str] = [
    "Novak", "Okafor", "Lindqvist", "Moreau", "Castellanos", "Haddad",
    "Bergstrom", "Tanaka", "Osei", "Petrov", "Villanueva", "Kowalski",
    "Ferreira", "Nakamura", "Ahlgren", "Mbeki", "Rossi", "Vance", "Duarte",
    "Klein", "Ibrahim", "Sorensen", "Marchetti", "Adeyemi", "Whitfield",
    "Zielinski", "Bauer", "Kaur", "Alvarez", "Larsen", "Oyelaran",
    "Hoffmann", "Park", "Brennan", "Calderon", "Sultana", "Vogel", "Ueda",
]

# Unicode 姓名（用于检验编码、撇号与大小写边界处理）
UNICODE_FIRST_NAMES: List[str] = [
    "Zoë", "José", "Søren", "Åsa", "Élodie", "Mihály", "Björn", "Renée",
]

UNICODE_LAST_NAMES: List[str] = [
    "Åström", "Núñez", "Kjær", "Brontë", "Đurić", "Müller", "Ríos", "Škoda",
]

APOSTROPHE_LAST_NAMES: List[str] = [
    "O'Brien", "D'Angelo", "O'Connor", "N'Guyen", "D'Arcy",
]

ALL_FIRST_NAMES: List[str] = FIRST_NAMES + UNICODE_FIRST_NAMES
ALL_LAST_NAMES: List[str] = LAST_NAMES + UNICODE_LAST_NAMES + APOSTROPHE_LAST_NAMES

# 标题式前缀触发的姓氏候选（避免把普通单词误判为姓名）
TITLE_PATTERN = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s+"
    r"([^\W\d_][\w'’.-]{1,24}(?:\s+[A-Z]\.)?(?:\s+[^\W\d_][\w'’.-]{1,24})?)",
    re.UNICODE
)

# ---------------------------------------------------------------------------
# 机构 / 地名
# ---------------------------------------------------------------------------
INSTITUTION_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z]{2,20}(?:\s+[A-Z][A-Za-z]{2,20}){0,2}\s+"
    r"(?:Hospital|Medical Center|Clinic|Health System|Infirmary))\b"
)

CITY_POOL: List[str] = [
    "Ashford", "Briarwood", "Cedar Falls", "Dunmore", "Eastvale",
    "Fairhaven", "Glenrock", "Harlow", "Ironbridge", "Jesmond",
    "Kingsport", "Larkspur", "Millbrook", "Northgate", "Oakridge",
    "Pinehurst", "Quarry Bay", "Redcliff", "Stonebury", "Thornhill",
]

OCCUPATION_POOL: List[str] = [
    "elementary school teacher", "long-haul truck driver", "pastry chef",
    "night-shift warehouse supervisor", "hospital pharmacist",
    "civil engineer", "farm equipment mechanic", "retail cashier",
    "software tester", "home health aide",
]

# 职业 -> 泛化类别
OCCUPATION_GENERALIZE: Dict[str, str] = {
    "teacher": "an education-sector worker",
    "driver": "a transport-sector worker",
    "chef": "a food-service worker",
    "warehouse": "a logistics worker",
    "pharmacist": "a pharmacy worker",
    "engineer": "an engineering professional",
    "mechanic": "a maintenance worker",
    "cashier": "a retail worker",
    "tester": "an information-technology worker",
    "aide": "a home-care worker",
}

# ---------------------------------------------------------------------------
# 临床概念（下游医学信息抽取的代理词典）
# ---------------------------------------------------------------------------
CONDITIONS: List[str] = [
    "type 2 diabetes mellitus", "multiple sclerosis", "chronic kidney disease",
    "essential hypertension", "asthma", "rheumatoid arthritis",
    "heart failure with reduced ejection fraction", "major depressive disorder",
    "hypothyroidism", "atrial fibrillation", "ulcerative colitis",
    "community-acquired pneumonia",
]

MEDICATIONS: List[str] = [
    "metformin", "insulin glargine", "lisinopril", "atorvastatin",
    "levothyroxine", "apixaban", "methotrexate", "sertraline",
    "budesonide-formoterol", "furosemide", "amoxicillin-clavulanate",
    "prednisone",
]

LAB_TESTS: List[str] = [
    "HbA1c", "serum creatinine", "eGFR", "hemoglobin", "TSH",
    "LDL cholesterol", "potassium", "C-reactive protein", "platelet count",
    "B-type natriuretic peptide",
]

CLINICAL_LEXICON: Dict[str, List[str]] = {
    "condition": CONDITIONS,
    "medication": MEDICATIONS,
    "lab": LAB_TESTS,
}

# 困难负样本：形似标识符但非 PHI 的片段（用于评价误处理率）
HARD_NEGATIVE_PHRASES: List[str] = [
    "MS",              # 疾病缩写，可能被误判为姓名缩写
    "May",             # 月份，也可能是名字
    "April",           # 月份
    "Albert",          # 人名/疾病名混淆风险（如 Alzheimer 无关）
    "140/90",          # 血压
    "COVID-19",        # 含连字符与数字
    "sepsis-3",        # 临床评分
    "room 12",         # 房间号
    "stage 3",         # 分期
    "vitamin B12",     # 含数字
]

# ---------------------------------------------------------------------------
# 泛化 / 语义替换 / 假名化资源
# ---------------------------------------------------------------------------
SEMANTIC_REPLACEMENTS: Dict[str, str] = {
    "HOSPITAL": "a tertiary care center",
    "ORGANIZATION": "a public or private organization",
    "GEOGRAPHIC_LOCATION": "the local area",
    "ADDRESS": "the patient's home area",
    "OCCUPATION": "a community worker",
    "DEMOGRAPHIC": "a personal characteristic",
    "DATE": "several months ago",
    "AGE": "middle-aged",
    "ZIP": "a nearby postal area",
}

MASK_LABELS: Dict[str, str] = {
    "NAME": "NAME",
    "MRN": "MEDICAL_RECORD_NUMBER",
    "SSN": "SOCIAL_SECURITY_NUMBER",
    "PHONE": "PHONE",
    "EMAIL": "EMAIL",
    "ADDRESS": "ADDRESS",
    "HOSPITAL": "HOSPITAL",
    "ORGANIZATION": "ORGANIZATION",
    "ID_NUMBER": "IDENTIFIER",
    "URL": "URL",
    "DATE": "DATE",
    "AGE": "AGE",
    "GEOGRAPHIC_LOCATION": "LOCATION",
    "ZIP": "ZIP",
    "OCCUPATION": "OCCUPATION",
    "DEMOGRAPHIC": "DEMOGRAPHIC",
}

PSEUDONYM_FIRST_NAMES: List[str] = [
    "Arden", "Blake", "Corbin", "Dale", "Ellis", "Frankie", "Gale", "Harper",
    "Indigo", "Jordan", "Kai", "Lane", "Morgan", "Noel", "Oakley", "Parker",
    "Quinn", "Reese", "Sage", "Tatum",
]

PSEUDONYM_LAST_NAMES: List[str] = [
    "Ashby", "Bellamy", "Cavanagh", "Delacroix", "Everett", "Fairbanks",
    "Gallagher", "Hollis", "Isley", "Jarvis", "Kingsley", "Lockhart",
    "Merrick", "Northcott", "Orwell", "Pemberton", "Quillon", "Rutherford",
    "Sinclair", "Thackeray",
]

PSEUDONYM_CITIES: List[str] = [
    "Westbrook", "Elmstead", "Portland Heights", "Riverton", "Clearwater",
    "Brookfield", "Ashgrove", "Kingsmere",
]

# 假名化机构池必须与语料中的真实机构名不重合，否则等同"伪脱敏"
PSEUDONYM_HOSPITALS: List[str] = [
    "Alder Grove Medical Center", "Stonebridge Health Campus",
    "Cedar Hollow Clinic", "Westmere Regional Hospital",
    "Bracken Hill Medical Center", "Lomond Health Campus",
]

# 通用机构（非医疗机构）假名池，避免把 ORG 误映射为 HOSPITAL 后复用医院假名池
PSEUDONYM_ORGANIZATIONS: List[str] = [
    "Halcyon Institute", "Meridian Foundation", "Northbridge Association",
    "Solstice Council", "Verdant Union", "Crescent Agency",
]

# 月份解析（含缩写，用于非标准日期泛化/平移）
MONTHS: Dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

# 机构简称：真实临床文本中反复以缩写回指，构成典型链接风险
HOSPITAL_ABBREVIATIONS: Dict[str, str] = {
    "Methodist Hospital": "MTH",
    "Riverside General Hospital": "RGH",
    "Lakeview Health System": "LHS",
    "Summit Regional Hospital": "SRH",
    "Brookline Clinic": "BKL",
    "Pinecrest Medical Center": "PMC",
}


def parse_date_parts(text: str) -> Optional[Tuple[int, int, int]]:
    """解析常见英文日期格式（含缩写与两位数年份），返回 (year, month, day)。"""
    stripped = text.strip()

    match = re.search(
        r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
        stripped)
    if match:
        month = MONTHS.get(match.group(1).lower())
        if month:
            return int(match.group(3)), month, int(match.group(2))

    # 12 Apr 23 / 12 April 2023
    match = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{2,4})\b",
        stripped)
    if match:
        month = MONTHS.get(match.group(2).lower())
        if month:
            year = int(match.group(3))
            if year < 100:
                year += 2000
            return year, month, int(match.group(1))

    # the 12th of April, 2023
    match = re.search(
        r"\bthe\s+(\d{1,2})(?:st|nd|rd|th)?\s+of\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b",
        stripped)
    if match:
        month = MONTHS.get(match.group(2).lower())
        if month:
            return int(match.group(3)), month, int(match.group(1))

    match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", stripped)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3))

    match = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", stripped)
    if match:
        return int(match.group(3)), int(match.group(1)), int(match.group(2))

    match = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{2})\b", stripped)
    if match:
        return 2000 + int(match.group(3)), int(match.group(1)), int(
            match.group(2))

    match = re.search(r"\b([A-Za-z]{3,9})\s+(\d{4})\b", stripped)
    if match:
        month = MONTHS.get(match.group(1).lower())
        if month:
            return int(match.group(2)), month, 1

    return None


def clinical_terms_in_text(text: str) -> List[Tuple[str, str, int, int]]:
    """词典匹配临床概念，返回 (term, category, start, end)。

    这是下游"医学信息抽取"的可复现代理实现，后续可替换为真实模型。
    """
    found: List[Tuple[str, str, int, int]] = []
    for category, terms in CLINICAL_LEXICON.items():
        for term in terms:
            pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
            for match in pattern.finditer(text):
                found.append(
                    (text[match.start():match.end()], category,
                     match.start(), match.end()))
    found.sort(key=lambda item: (item[2], item[3]))
    return found
