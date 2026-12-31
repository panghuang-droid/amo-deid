"""生成全合成长篇临床开发/预实验语料（含金标准、困难负样本、临床概念）。

覆盖面（按需求逐项）：
- 9 个模板族，其中 2 族（影像报告、分子肿瘤委员会）仅用于 test 划分；
- 直接标识符：姓名（含重复提及、缩写姓名、机构简称）、MRN、SSN、电话、邮箱、
  地址、邮编、机构名、日期（多种非标准写法）、嵌套编号；
- 准标识符：年龄、地理、职业；
- 困难负样本：形似标识符但非 PHI 的片段；
- 相邻实体（"Anna Novak, MRN-..."）与嵌套编号（"MRN-xxx-A"）；
- Unicode 姓名与撇号姓名；
- 临床关键信息（诊断/药物/检验）与 PHI 相邻，用于测量过度脱敏导致的效用损失；
- 按虚拟患者隔离 train/dev/test，test 额外包含未见模板族。

全部内容为合成数据，不含真实患者信息；不得用于 ASQ-PHI 调参。

用法：
    python tools/generate_dev_corpus.py --n 500 --seed 20261230 \
        --out data/pre/pre_corpus.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid import lexicon  # noqa: E402

HOSPITALS = [
    "Methodist Hospital", "Riverside General Hospital", "Lakeview Health System",
    "Summit Regional Hospital", "Brookline Clinic", "Pinecrest Medical Center",
]

STREETS = [
    "118 Maple Ridge Road", "47 Dunmore Lane", "902 Larkspur Avenue",
    "23 Windermere Street", "315 Kingsport Boulevard", "8 Quarry Bend Drive",
]

SPLITS = ["train", "train", "train", "dev", "test"]
CORPUS_VERSION = "pre-corpus-v3"

SHARED_TEMPLATES = [
    "discharge_summary", "referral_letter", "progress_note", "triage_note",
    "oncology_consult", "ed_note", "nursing_handoff",
]
HOLDOUT_TEMPLATES = ["radiology_report", "tumor_board"]

HARD_NEGATIVE_SENTENCES = [
    "Blood pressure was 140/90 on arrival and improved with rest.",
    "The patient had COVID-19 in the previous winter and recovered fully.",
    "Sepsis-3 criteria were applied at triage without triggering the pathway.",
    "Imaging showed stage 3 changes in the lower lobes.",
    "Vitamin B12 replacement was continued during the admission.",
    "She was moved to room 12 after the night shift handover.",
    "MS relapse was excluded after the MRI review.",
    "The Albert staging system was used for documentation only.",
    "Fraction 3 of the radiotherapy course was delivered without reaction.",
    "Sodium was 140 mmol/L and potassium 4.1 mmol/L on the morning panel.",
]

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
MONTH_ABBR = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
    "Nov", "Dec",
]


class TextBuilder:
    """逐段构建文本并记录精确字符偏移的金标准片段。"""

    def __init__(self) -> None:
        self._parts: List[str] = []
        self._length = 0
        self.phi: List[Dict[str, object]] = []
        self.hard_negatives: List[Dict[str, object]] = []
        self.clinical_terms: List[Dict[str, object]] = []
        self.hard_sentences_used: set = set()

    def add(self, text: str) -> "TextBuilder":
        self._parts.append(text)
        self._length += len(text)
        return self

    def add_phi(self, text: str, entity_type: str,
                nested: bool = False) -> "TextBuilder":
        start = self._length
        self.add(text)
        item = {
            "type": entity_type, "text": text,
            "start": start, "end": start + len(text)}
        if nested:
            item["nested"] = True
        self.phi.append(item)
        return self

    def add_hard_negative(self, text: str) -> "TextBuilder":
        start = self._length
        self.add(text)
        self.hard_negatives.append({
            "text": text, "start": start, "end": start + len(text)})
        return self

    def add_clinical(self, text: str, category: str) -> "TextBuilder":
        start = self._length
        self.add(text)
        self.clinical_terms.append({
            "term": text, "category": category,
            "start": start, "end": start + len(text)})
        return self

    def text(self) -> str:
        return "".join(self._parts)


@dataclass
class VirtualPatient:
    vp_id: str
    first: str
    last: str
    mrn: str
    dob: str
    age: int
    phone: str
    email: str
    address: str
    city: str
    zip_code: str
    occupation: str
    hospital: str
    physician_first: str
    physician_last: str
    admission_date: str
    followup_date: str
    ssn: str
    accession: str
    date_abbr: str
    date_short: str
    date_slash: str
    date_of: str
    dob_slash: str

    @property
    def full_name(self) -> str:
        return "{} {}".format(self.first, self.last)

    @property
    def initial_name(self) -> str:
        return "{} {}.".format(self.first, self.last[0])

    @property
    def hospital_abbr(self) -> str:
        return lexicon.HOSPITAL_ABBREVIATIONS.get(self.hospital, "HSP")

    @property
    def nested_mrn(self) -> str:
        return "{}-A".format(self.mrn)


def make_patient(index: int, rng: random.Random,
                 used_names: set) -> VirtualPatient:
    while True:
        if rng.random() < 0.25:
            first = rng.choice(lexicon.UNICODE_FIRST_NAMES)
        else:
            first = rng.choice(lexicon.FIRST_NAMES)
        if rng.random() < 0.2:
            last = rng.choice(lexicon.APOSTROPHE_LAST_NAMES)
        elif rng.random() < 0.3:
            last = rng.choice(lexicon.UNICODE_LAST_NAMES)
        else:
            last = rng.choice(lexicon.LAST_NAMES)
        if (first, last) not in used_names:
            used_names.add((first, last))
            break

    age = rng.randint(19, 88)
    month_index = rng.randint(0, 11)
    day = rng.randint(1, 28)
    year = 2023
    birth_year = year - age
    admission = "{} {}, {}".format(MONTH_NAMES[month_index], day, year)
    followup = "{}-{:02d}-{:02d}".format(
        year, rng.randint(6, 12), rng.randint(1, 28))
    dob = "{} {}, {}".format(
        MONTH_NAMES[rng.randint(0, 11)], rng.randint(1, 28), birth_year)
    return VirtualPatient(
        vp_id="vp{:04d}".format(index),
        first=first, last=last,
        mrn="MRN-{:07d}".format(rng.randint(1000000, 9999999)),
        dob=dob, age=age,
        phone="(555) {:03d}-{:04d}".format(rng.randint(200, 989),
                                           rng.randint(1000, 9999)),
        email="{}.{}@example.org".format(
            first.lower().replace("ë", "e").replace("é", "e").replace(
                "ø", "o").replace("å", "a").replace("ö", "o"),
            last.lower().replace("'", "").replace("ë", "e").replace(
                "ñ", "n").replace("ø", "o").replace("å", "a")),
        address=rng.choice(STREETS),
        city=rng.choice(lexicon.CITY_POOL),
        zip_code="{:05d}".format(rng.randint(10000, 99999)),
        occupation=rng.choice(lexicon.OCCUPATION_POOL),
        hospital=rng.choice(HOSPITALS),
        physician_first=rng.choice(lexicon.FIRST_NAMES),
        physician_last=rng.choice(lexicon.LAST_NAMES),
        admission_date=admission,
        followup_date=followup,
        ssn="{}-{}-{}".format(rng.randint(100, 899), rng.randint(10, 99),
                              rng.randint(1000, 9999)),
        accession="{}-{:04d}-{}".format(
            rng.randint(10, 99), rng.randint(1000, 9999),
            rng.choice("ABCDEF")),
        date_abbr="{}. {}{}, {}".format(
            MONTH_ABBR[month_index], day,
            "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(
                day % 10, "th"), year),
        date_short="{} {} {:02d}".format(day, MONTH_ABBR[month_index], year % 100),
        date_slash="{:02d}/{:02d}/{:02d}".format(
            month_index + 1, day, year % 100),
        date_of="the {}{} of {}, {}".format(
            day,
            "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(
                day % 10, "th"),
            MONTH_NAMES[month_index], year),
        dob_slash="{:02d}/{:02d}/{:02d}".format(
            rng.randint(1, 12), rng.randint(1, 28), birth_year % 100),
    )


def _clinical_triplet(rng: random.Random) -> Tuple[str, str, str]:
    return (rng.choice(lexicon.CONDITIONS), rng.choice(lexicon.MEDICATIONS),
            rng.choice(lexicon.LAB_TESTS))


def _add_hard_negative(builder: TextBuilder, rng: random.Random) -> None:
    candidates = [
        s for s in HARD_NEGATIVE_SENTENCES
        if s not in builder.hard_sentences_used]
    if not candidates:
        return
    sentence = rng.choice(candidates)
    builder.hard_sentences_used.add(sentence)
    builder.add_hard_negative(sentence)
    builder.add(" ")


# ---------------------------------------------------------------------------
# 模板族
# ---------------------------------------------------------------------------
def template_discharge_summary(builder: TextBuilder, rng: random.Random,
                               vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Discharge summary. Patient: ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", medical record number ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(". Date of birth: ")
    builder.add_phi(vp.dob, "DATE")
    builder.add(". Admission date: ")
    builder.add_phi(vp.admission_date, "DATE")
    builder.add(". ")
    builder.add("The patient is a ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(" adult with ")
    builder.add_clinical(condition, "condition")
    builder.add(" who works as a ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(" and lives in ")
    builder.add_phi(vp.city, "GEOGRAPHIC_LOCATION")
    builder.add(", ZIP ")
    builder.add_phi(vp.zip_code, "ZIP")
    builder.add(". Home address on file: ")
    builder.add_phi(vp.address, "ADDRESS")
    builder.add(". Reachable at ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(" or ")
    builder.add_phi(vp.email, "EMAIL")
    builder.add(". ")
    builder.add("Transferred from ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(" after initial stabilisation. ")
    builder.add("Inpatient course was complicated by fluctuating control of ")
    builder.add_clinical(condition, "condition")
    builder.add("; ")
    builder.add_clinical(medication, "medication")
    builder.add(" was continued and ")
    builder.add_clinical(lab, "lab")
    builder.add(" was checked daily. ")
    builder.add("Attending physician: Dr. ")
    builder.add_phi(vp.physician_last, "NAME")
    builder.add(". ")
    _add_hard_negative(builder, rng)
    builder.add("At review, ")
    builder.add_phi(vp.first + " " + vp.last, "NAME")
    builder.add(" reported improvement and ")
    builder.add_clinical(lab, "lab")
    builder.add(" returned towards baseline. ")
    builder.add("Clinic follow-up is scheduled for ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(" with the same care team.")


def template_referral_letter(builder: TextBuilder, rng: random.Random,
                             vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Dear Colleague, thank you for seeing ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", a ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(" patient under my care at ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(". Occupation: ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(". ")
    builder.add("The referral relates to ")
    builder.add_clinical(condition, "condition")
    builder.add(" that has been only partially controlled on ")
    builder.add_clinical(medication, "medication")
    builder.add(" despite documented adherence. ")
    builder.add("Recent ")
    builder.add_clinical(lab, "lab")
    builder.add(" trended upward over three months. ")
    _add_hard_negative(builder, rng)
    builder.add("Hospital record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" contains the full medication history. The patient can be "
                "reached at ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(" and lives near ")
    builder.add_phi(vp.city, "GEOGRAPHIC_LOCATION")
    builder.add(". ")
    builder.add("Date of referral: ")
    builder.add_phi(vp.date_short, "DATE")
    builder.add(" per the transferring unit. ")
    builder.add("I would be grateful for an opinion on escalation of therapy "
                "and on whether further imaging is warranted before the next "
                "review. Sincerely, Dr. ")
    builder.add_phi(vp.physician_last, "NAME")
    builder.add(".")


def template_progress_note(builder: TextBuilder, rng: random.Random,
                           vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Progress note. Bedside review of ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" (")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(") on ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(". ")
    builder.add("The patient reports improving exercise tolerance since "
                "starting ")
    builder.add_clinical(medication, "medication")
    builder.add(". Vitals stable; ")
    builder.add_clinical(lab, "lab")
    builder.add(" was repeated this morning and reviewed with the team. ")
    _add_hard_negative(builder, rng)
    builder.add("Assessment: ")
    builder.add_clinical(condition, "condition")
    builder.add(" remains the dominant problem. Social history unchanged: ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(", residing in ")
    builder.add_phi(vp.city, "GEOGRAPHIC_LOCATION")
    builder.add(". Family contact number ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(" confirmed for discharge planning. ")
    builder.add("Ms. ")
    builder.add_phi(vp.last, "NAME")
    builder.add(" asked whether ")
    builder.add_clinical(medication, "medication")
    builder.add(" can be taken with food. Plan: continue current regimen, "
                "repeat ")
    builder.add_clinical(lab, "lab")
    builder.add(" in two weeks, and review in clinic with Dr. ")
    builder.add_phi(vp.physician_last, "NAME")
    builder.add(".")


def template_triage_note(builder: TextBuilder, rng: random.Random,
                         vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Telephone triage note. Caller identified herself as ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", date of birth ")
    builder.add_phi(vp.dob_slash, "DATE")
    builder.add(", calling from ")
    builder.add_phi(vp.address, "ADDRESS")
    builder.add(". Callback number ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(", email ")
    builder.add_phi(vp.email, "EMAIL")
    builder.add(". ")
    builder.add("She describes two days of worsening breathlessness attributed "
                "to ")
    builder.add_clinical(condition, "condition")
    builder.add(" and asks whether ")
    builder.add_clinical(medication, "medication")
    builder.add(" should be increased. ")
    _add_hard_negative(builder, rng)
    builder.add("Advised to attend ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(" for same-day review and repeat ")
    builder.add_clinical(lab, "lab")
    builder.add(". Patient is a ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(" ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(" and reported that a colleague will drive her in. Insurance "
                "identifier ")
    builder.add_phi(vp.ssn, "SSN")
    builder.add(" was read out for registration, and the call ended with "
                "safety-netting advice.")


def template_oncology_consult(builder: TextBuilder, rng: random.Random,
                              vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Oncology consultation. The patient, ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", was seen at ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(" on ")
    builder.add_phi(vp.date_of, "DATE")
    builder.add(". ")
    builder.add("Pathology review confirmed ")
    builder.add_clinical(condition, "condition")
    builder.add(" and the current plan is ")
    builder.add_clinical(medication, "medication")
    builder.add(" with monitoring of ")
    builder.add_clinical(lab, "lab")
    builder.add(". ")
    _add_hard_negative(builder, rng)
    builder.add("The patient is a ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(" ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(" living in ")
    builder.add_phi(vp.city, "GEOGRAPHIC_LOCATION")
    builder.add(" with a spouse and two adult children. Records under ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" were requested from the referring site. Direct line ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(". ")
    builder.add("Next cycle is booked for ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(" and toxicity review will be repeated before then.")


def template_ed_note(builder: TextBuilder, rng: random.Random,
                     vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Emergency department note. ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(", arrived by ambulance at ")
    builder.add_phi(vp.date_slash, "DATE")
    builder.add(" with acute worsening of ")
    builder.add_clinical(condition, "condition")
    builder.add(". ")
    builder.add("Initial ")
    builder.add_clinical(lab, "lab")
    builder.add(" was sent and ")
    builder.add_clinical(medication, "medication")
    builder.add(" was given intravenously. ")
    _add_hard_negative(builder, rng)
    builder.add("Reviewed with the admitting team at ")
    builder.add_phi(vp.hospital_abbr, "HOSPITAL")
    builder.add(" (")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add("). ")
    builder.add("Patient is a ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(" ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(" living at ")
    builder.add_phi(vp.address, "ADDRESS")
    builder.add(". ")
    builder.add("Emergency contact ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(" confirmed. ")
    builder.add("At handover, ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" was stable and awaiting bed allocation, and the family had "
                "been updated by the attending physician.")


def template_nursing_handoff(builder: TextBuilder, rng: random.Random,
                             vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Nursing handoff. Bed 4: ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(", admitted for ")
    builder.add_clinical(condition, "condition")
    builder.add(". ")
    builder.add("Overnight observations were stable, ")
    builder.add_clinical(medication, "medication")
    builder.add(" given at 22:00, and ")
    builder.add_clinical(lab, "lab")
    builder.add(" is due at 06:00. ")
    _add_hard_negative(builder, rng)
    builder.add("Daughter called twice on ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(" asking about discharge. ")
    builder.add("Patient's sister, who also acts as carer, is ")
    builder.add_phi(vp.first + " " + vp.last, "NAME")
    builder.add(" per the chart, and she works as a ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(" locally. ")
    builder.add("Allergies reviewed with Ms. ")
    builder.add_phi(vp.last, "NAME")
    builder.add(" and documented. ")
    builder.add("Plan for the next shift: mobilise with physiotherapy, repeat ")
    builder.add_clinical(lab, "lab")
    builder.add(", and confirm the follow-up appointment on ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(" at ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(".")


def template_radiology_report(builder: TextBuilder, rng: random.Random,
                              vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Radiology report. Accession ")
    builder.add_phi(vp.accession, "ID_NUMBER")
    builder.add(", study performed ")
    builder.add_phi(vp.date_abbr, "DATE")
    builder.add(" at ")
    builder.add_phi(vp.hospital_abbr, "HOSPITAL")
    builder.add(". ")
    builder.add("Clinical indication: known ")
    builder.add_clinical(condition, "condition")
    builder.add(" on ")
    builder.add_clinical(medication, "medication")
    builder.add("; assess response. ")
    _add_hard_negative(builder, rng)
    builder.add("Findings: compared with the prior study, there is partial "
                "improvement in the previously described abnormality. ")
    builder.add("Laboratory correlation: ")
    builder.add_clinical(lab, "lab")
    builder.add(" from the same day was reviewed. ")
    builder.add("Patient identifiers were confirmed against ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" and the linked master record ")
    builder.add_phi(vp.nested_mrn, "MRN", nested=True)
    builder.add(". ")
    builder.add("Reported by Dr. ")
    builder.add_phi(vp.physician_last, "NAME")
    builder.add(" and verified by the on-call radiographer. Recommend "
                "correlation with the clinical course and repeat imaging if "
                "symptoms persist.")


def template_tumor_board(builder: TextBuilder, rng: random.Random,
                         vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Molecular tumour board summary. Case ")
    builder.add_phi(vp.accession, "ID_NUMBER")
    builder.add(" (")
    builder.add_phi(vp.mrn, "MRN")
    builder.add("), reviewed on ")
    builder.add_phi(vp.date_abbr, "DATE")
    builder.add(". ")
    builder.add("The patient, ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", has ")
    builder.add_clinical(condition, "condition")
    builder.add(" and is currently on ")
    builder.add_clinical(medication, "medication")
    builder.add(". Sequencing was requested with ")
    builder.add_clinical(lab, "lab")
    builder.add(" as the monitoring marker. ")
    _add_hard_negative(builder, rng)
    builder.add("Specimen tracking links ")
    builder.add_phi(vp.nested_mrn, "MRN", nested=True)
    builder.add(" to the original block and to the slide set held at ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(". ")
    builder.add("The family history was discussed with ")
    builder.add_phi(vp.first + " " + vp.last, "NAME")
    builder.add(" and consent was documented. ")
    builder.add("Aged ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(", working as a ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(", the patient prefers oral regimens where possible. ")
    builder.add("Board recommendation: continue current therapy, re-image in "
                "eight weeks, and re-review after the next ")
    builder.add_clinical(lab, "lab")
    builder.add(" result.")


TEMPLATES = {
    "discharge_summary": template_discharge_summary,
    "referral_letter": template_referral_letter,
    "progress_note": template_progress_note,
    "triage_note": template_triage_note,
    "oncology_consult": template_oncology_consult,
    "ed_note": template_ed_note,
    "nursing_handoff": template_nursing_handoff,
    "radiology_report": template_radiology_report,
    "tumor_board": template_tumor_board,
}

SHORT_LAST_NAMES = ["Li", "Wu", "Xu", "Ye"]


def _short_name(rng: random.Random) -> Tuple[str, str]:
    return (rng.choice(lexicon.UNICODE_FIRST_NAMES),
            rng.choice(SHORT_LAST_NAMES))


# ---------------------------------------------------------------------------
# 困难样本模板（每个模板对应一个分层标签 stratum）
# ---------------------------------------------------------------------------
def hard_phi_in_clinical(builder: TextBuilder, rng: random.Random,
                         vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Consultation note. Under the ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(" protocol for ")
    builder.add_clinical(condition, "condition")
    builder.add(", ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" was started on ")
    builder.add_clinical(medication, "medication")
    builder.add(" with ")
    builder.add_clinical(lab, "lab")
    builder.add(" monitoring. ")
    builder.add("The ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" cohort was reviewed at the same meeting, and the recorded "
                "threshold for ")
    builder.add_clinical(lab, "lab")
    builder.add(" was unchanged. ")
    builder.add("Aged ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(", the patient works as a ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(". Follow-up is booked for ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(" at ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(".")


def hard_homograph(builder: TextBuilder, rng: random.Random,
                   vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Clinic review with ")
    # 医生姓名与患者姓名同为需要评价的直接标识符，必须计入金标准
    builder.add_phi("Dr. Park", "NAME")
    builder.add(", who leads the specialist service. ")
    builder.add_hard_negative("Parkinson protocol")
    builder.add(" was applied to ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" because of progressive ")
    builder.add_clinical(condition, "condition")
    builder.add(". ")
    builder.add_phi("Dr. Graves", "NAME")
    builder.add(" reviewed the imaging and ")
    builder.add_hard_negative("Graves disease")
    builder.add(" was excluded. ")
    builder.add("Current therapy: ")
    builder.add_clinical(medication, "medication")
    builder.add(", with ")
    builder.add_clinical(lab, "lab")
    builder.add(" checked monthly. Record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(", seen on ")
    builder.add_phi(vp.admission_date, "DATE")
    builder.add(". ")
    builder.add("The patient lives in ")
    builder.add_phi(vp.city, "GEOGRAPHIC_LOCATION")
    builder.add(" and works as a ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(".")


def hard_abbrev_conflict(builder: TextBuilder, rng: random.Random,
                         vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Neurology note. ")
    builder.add_hard_negative("MS relapse")
    builder.add(" was the working diagnosis, and the patient was discussed at ")
    builder.add_phi(vp.hospital_abbr, "HOSPITAL")
    builder.add(" (")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add("). ")
    builder.add("The patient, ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", was started on ")
    builder.add_clinical(medication, "medication")
    builder.add(" for ")
    builder.add_clinical(condition, "condition")
    builder.add(". ")
    builder.add("Repeat ")
    builder.add_clinical(lab, "lab")
    builder.add(" is scheduled after the next infusion. ")
    builder.add("Registration used ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" and the appointment letter went to ")
    builder.add_phi(vp.address, "ADDRESS")
    builder.add(".")


def hard_date_numeric(builder: TextBuilder, rng: random.Random,
                      vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Triage entry. ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" was reviewed on ")
    builder.add_phi(vp.date_short, "DATE")
    builder.add(". ")
    builder.add_hard_negative("140/90")
    builder.add(" was recorded initially, and ")
    builder.add_hard_negative("sepsis-3")
    builder.add(" screening was negative. ")
    builder.add_hard_negative("stage 3")
    builder.add(" changes were noted on imaging. ")
    builder.add("Current medication is ")
    builder.add_clinical(medication, "medication")
    builder.add(" for ")
    builder.add_clinical(condition, "condition")
    builder.add("; ")
    builder.add_clinical(lab, "lab")
    builder.add(" was repeated. ")
    builder.add("Call back on ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(" for results. Record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" updated on ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(".")


def hard_nested_id(builder: TextBuilder, rng: random.Random,
                   vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Laboratory report. Specimen ")
    builder.add_phi(vp.accession, "ID_NUMBER")
    builder.add(" was linked to ")
    builder.add_phi(vp.nested_mrn, "MRN", nested=True)
    builder.add(" and to the master record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(". ")
    builder.add("Assay for ")
    builder.add_clinical(lab, "lab")
    builder.add(" was performed while the patient remained on ")
    builder.add_clinical(medication, "medication")
    builder.add(" for ")
    builder.add_clinical(condition, "condition")
    builder.add(". ")
    builder.add("The requesting clinician was Dr. ")
    builder.add_phi(vp.physician_last, "NAME")
    builder.add(", results released on ")
    builder.add_phi(vp.date_abbr, "DATE")
    builder.add(". Contact for queries: ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add(".")


def hard_repeat_mention(builder: TextBuilder, rng: random.Random,
                        vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    builder.add("Ward round. ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" was reviewed at the bedside. ")
    builder.add_phi(vp.first + " " + vp.last, "NAME")
    builder.add(" reported better sleep, and ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(" tolerated oral intake. ")
    builder.add("Medication ")
    builder.add_clinical(medication, "medication")
    builder.add(" was continued for ")
    builder.add_clinical(condition, "condition")
    builder.add(", with ")
    builder.add_clinical(lab, "lab")
    builder.add(" checked twice. ")
    builder.add("Ms. ")
    builder.add_phi(vp.last, "NAME")
    builder.add(" asked about discharge, and Dr. ")
    builder.add_phi(vp.physician_last, "NAME")
    builder.add(" confirmed the plan for ")
    builder.add_phi(vp.followup_date, "DATE")
    builder.add(". Record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" updated; record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(" also flagged for audit.")


def hard_same_name(builder: TextBuilder, rng: random.Random,
                   vp: VirtualPatient) -> None:
    condition_a, medication_a, lab_a = _clinical_triplet(rng)
    condition_b, medication_b, lab_b = _clinical_triplet(rng)
    second_mrn = "MRN-{:07d}".format(rng.randint(1000000, 9999999))
    builder.add("Shared surname alert. Two patients with the same name were "
                "admitted on the same day. Patient one, ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add(", has ")
    builder.add_clinical(condition_a, "condition")
    builder.add(" and takes ")
    builder.add_clinical(medication_a, "medication")
    builder.add(". Patient two, ")
    builder.add_phi(vp.full_name, "NAME")
    builder.add(", record ")
    builder.add_phi(second_mrn, "MRN")
    builder.add(", has ")
    builder.add_clinical(condition_b, "condition")
    builder.add(" and takes ")
    builder.add_clinical(medication_b, "medication")
    builder.add(". ")
    builder.add("Laboratory work for patient one included ")
    builder.add_clinical(lab_a, "lab")
    builder.add("; for patient two, ")
    builder.add_clinical(lab_b, "lab")
    builder.add(". Both were reviewed on ")
    builder.add_phi(vp.admission_date, "DATE")
    builder.add(".")


def hard_unicode_short(builder: TextBuilder, rng: random.Random,
                       vp: VirtualPatient) -> None:
    condition, medication, lab = _clinical_triplet(rng)
    first, last = _short_name(rng)
    full = "{} {}".format(first, last)
    builder.add("Outpatient note. ")
    builder.add_phi(full, "NAME")
    builder.add(" attended with ")
    builder.add_clinical(condition, "condition")
    builder.add(" and was continued on ")
    builder.add_clinical(medication, "medication")
    builder.add(". ")
    builder.add_phi(lab, "lab")
    builder.add(" was ordered. Contact ")
    builder.add_phi(vp.phone, "PHONE")
    builder.add("; record ")
    builder.add_phi(vp.mrn, "MRN")
    builder.add("; seen on ")
    builder.add_phi(vp.date_abbr, "DATE")
    builder.add(" at ")
    builder.add_phi(vp.hospital, "HOSPITAL")
    builder.add(". ")
    builder.add("The patient is a ")
    builder.add_phi("{}-year-old".format(vp.age), "AGE")
    builder.add(" ")
    builder.add_phi(vp.occupation, "OCCUPATION")
    builder.add(" living at ")
    builder.add_phi(vp.address, "ADDRESS")
    builder.add(".")


HARD_TEMPLATES = {
    "hard_phi_in_clinical": hard_phi_in_clinical,
    "hard_homograph": hard_homograph,
    "hard_abbrev_conflict": hard_abbrev_conflict,
    "hard_date_numeric": hard_date_numeric,
    "hard_nested_id": hard_nested_id,
    "hard_repeat_mention": hard_repeat_mention,
    "hard_same_name": hard_same_name,
    "hard_unicode_short": hard_unicode_short,
}


def _choose_template(split: str, rng: random.Random,
                     hard_ratio: float = 0.0) -> Tuple[str, str]:
    """返回 (模板名, 分层标签)。

    hard_ratio 控制困难样本比例；test 划分额外覆盖 2 个未见模板族。
    """
    if hard_ratio > 0 and rng.random() < hard_ratio:
        return rng.choice(sorted(HARD_TEMPLATES)), "hard"
    if split == "test" and rng.random() < 0.4:
        return rng.choice(HOLDOUT_TEMPLATES), "normal"
    return rng.choice(SHARED_TEMPLATES), "normal"


def _validate_doc(doc: Dict[str, object]) -> List[str]:
    errors: List[str] = []
    text = doc["text"]
    for key in ("phi", "hard_negatives", "clinical_terms"):
        for item in doc[key]:
            start, end = int(item["start"]), int(item["end"])
            if end <= start:
                errors.append("{} 空区间 {}".format(key, item))
                continue
            if text[start:end] != item.get("text", item.get("term")):
                errors.append("{} 偏移不一致 {}".format(key, item))
    return errors


def audit_annotations(docs: List[Dict[str, object]]) -> Dict[str, object]:
    """标注一致性检查：医生姓名、机构缩写、重复提及、嵌套编号、日期边界。

    返回统计与失败清单；失败即视为语料不可用。
    """
    import re as _re
    doctor = _re.compile(r"\bDr\.\s+[A-Z][a-z]+")
    mrn = _re.compile(r"\bMRN-?\d{5,8}(?:-[A-Z0-9]{1,4})?\b")
    date = _re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|"
        r"Nov|Dec)\s+\d{1,2},?\s+\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|"
        r"\b\d{1,2}\s+[A-Z][a-z]{2}\s+\d{2}\b")
    stats = {"docs": len(docs), "doctor_mentions": 0,
             "doctor_uncovered": [], "mrn_mentions": 0, "mrn_uncovered": [],
             "date_mentions": 0, "date_uncovered": [],
             "repeated_gold_multi": 0, "phi_by_type": {},
             "bad_slices": []}
    for doc in docs:
        text = doc["text"]
        gold = doc["phi"]
        by_type: Dict[str, int] = {}
        for item in gold:
            by_type[item["type"]] = by_type.get(item["type"], 0) + 1
            start, end = int(item["start"]), int(item["end"])
            if text[start:end] != item["text"]:
                stats["bad_slices"].append(
                    {"doc_id": doc["doc_id"], "text": item["text"]})
        for key, value in by_type.items():
            stats["phi_by_type"][key] = stats["phi_by_type"].get(key, 0) + value
        for pattern, counter, uncovered in (
                (doctor, "doctor_mentions", "doctor_uncovered"),
                (mrn, "mrn_mentions", "mrn_uncovered"),
                (date, "date_mentions", "date_uncovered")):
            for match in pattern.finditer(text):
                stats[counter] += 1
                if not any(item["start"] < match.end()
                           and item["end"] > match.start() for item in gold):
                    stats[uncovered].append(
                        {"doc_id": doc["doc_id"], "surface": match.group(0)})
        surfaces = {}
        for item in gold:
            surfaces[item["text"]] = surfaces.get(item["text"], 0) + 1
        stats["repeated_gold_multi"] += sum(
            1 for value in surfaces.values() if value > 1)
    stats["passed"] = not (stats["doctor_uncovered"] or stats["mrn_uncovered"]
                          or stats["date_uncovered"] or stats["bad_slices"])
    return stats


def generate(n_docs: int, seed: int,
             hard_ratio: float = 0.0) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_names: set = set()
    n_patients = max(1, (n_docs + 1) // 2)
    patients = [make_patient(i + 1, rng, used_names) for i in range(n_patients)]

    docs: List[Dict[str, object]] = []
    for index in range(1, n_docs + 1):
        patient = patients[(index - 1) // 2 % len(patients)]
        split = SPLITS[int(patient.vp_id[2:]) % len(SPLITS)]
        template, difficulty = _choose_template(split, rng, hard_ratio)
        builder = TextBuilder()
        handler = HARD_TEMPLATES.get(template) or TEMPLATES[template]
        handler(builder, rng, patient)
        text = builder.text()
        doc = {
            "doc_id": "pre_{:05d}".format(index),
            "corpus_version": CORPUS_VERSION,
            "vp_id": patient.vp_id,
            "template": template,
            "stratum": template,
            "difficulty": difficulty,
            "split": split,
            "text": text,
            "phi": builder.phi,
            "hard_negatives": builder.hard_negatives,
            "clinical_terms": builder.clinical_terms,
        }
        problems = _validate_doc(doc)
        if problems:
            raise SystemExit(
                "生成语料自检失败（{}）：{}".format(doc["doc_id"], problems[:3]))
        docs.append(doc)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="生成全合成临床语料")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--out", default="data/pre/pre_corpus.jsonl")
    parser.add_argument("--hard-ratio", type=float, default=0.0,
                        help="困难样本比例（0-1），用于提高方法区分度")
    args = parser.parse_args()

    docs = generate(args.n, args.seed, args.hard_ratio)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if os.path.exists(args.out):
        raise SystemExit(
            "输出文件已存在，请换路径以避免覆盖：{}".format(args.out))

    with open(args.out, "w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    with open(args.out, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()

    split_counts: Dict[str, int] = {}
    template_counts: Dict[str, int] = {}
    stratum_counts: Dict[str, int] = {}
    difficulty_counts: Dict[str, int] = {}
    for doc in docs:
        split_counts[doc["split"]] = split_counts.get(doc["split"], 0) + 1
        key = "{}|{}".format(doc["split"], doc["template"])
        template_counts[key] = template_counts.get(key, 0) + 1
        stratum_key = "{}|{}".format(doc["split"], doc["stratum"])
        stratum_counts[stratum_key] = stratum_counts.get(stratum_key, 0) + 1
        difficulty_counts[doc["difficulty"]] = difficulty_counts.get(
            doc["difficulty"], 0) + 1

    manifest = {
        "generator": "tools/generate_dev_corpus.py",
        "corpus_version": CORPUS_VERSION,
        "n_docs": len(docs),
        "n_virtual_patients": len({doc["vp_id"] for doc in docs}),
        "seed": args.seed,
        "hard_ratio": args.hard_ratio,
        "split_counts": split_counts,
        "template_counts": template_counts,
        "stratum_counts": stratum_counts,
        "difficulty_counts": difficulty_counts,
        "holdout_templates": HOLDOUT_TEMPLATES,
        "phi_tags": sum(len(doc["phi"]) for doc in docs),
        "nested_phi": sum(
            1 for doc in docs for item in doc["phi"] if item.get("nested")),
        "unicode_name_docs": sum(
            1 for doc in docs
            if any(not item["text"].isascii() for item in doc["phi"]
                   if item["type"] == "NAME")),
        "apostrophe_name_docs": sum(
            1 for doc in docs
            if any("'" in item["text"] for item in doc["phi"]
                   if item["type"] == "NAME")),
        "clinical_terms": sum(len(doc["clinical_terms"]) for doc in docs),
        "hard_negatives": sum(len(doc["hard_negatives"]) for doc in docs),
        "self_check": "passed",
        "annotation_audit": audit_annotations(docs),
        "sha256": digest,
        "note": "全合成数据，仅用于方法开发与预实验；ASQ-PHI 保持冻结。",
    }
    manifest_path = os.path.join(os.path.dirname(args.out), "manifest.json")
    suffix = 0
    while os.path.exists(manifest_path):
        suffix += 1
        manifest_path = os.path.join(
            os.path.dirname(args.out), "manifest_{}.json".format(suffix))
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("语料：{}".format(args.out))


if __name__ == "__main__":
    main()
