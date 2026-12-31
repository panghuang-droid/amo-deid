"""TAB 敏感性对照检测器 B：Presidio 默认识别器 + spaCy 英文模型。

约束：
- 不修改 Presidio 的默认识别器、阈值或规则；仅把 NLP 引擎配置为当前环境
  已安装且与 Python 3.8 / spaCy 3.7 兼容的 ``en_core_web_md`` 3.7.1。
- 仅在独立环境 ``.venv_tab`` 中使用；主环境零依赖链不导入本模块。
- ORG / ORGANIZATION 只映射到通用内部类型 ``ORGANIZATION``，禁止映射为
  ``HOSPITAL``。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .detector import Detection

PRESIDIO_DETECTOR_VERSION = "presidio-sensitivity-control-v1"
PRESIDIO_SPACY_MODEL = "en_core_web_md"

PRIORITY: Dict[str, int] = {
    "EMAIL": 0, "URL": 1, "SSN": 2, "PHONE": 3, "DATE": 4, "ID_NUMBER": 5,
    "ADDRESS": 6, "ORGANIZATION": 7, "NAME": 8, "AGE": 9,
    "DEMOGRAPHIC": 10, "GEOGRAPHIC_LOCATION": 11,
}

PRESIDIO_TYPE_MAP: Dict[str, str] = {
    "PERSON": "NAME",
    "ORGANIZATION": "ORGANIZATION",
    "ORG": "ORGANIZATION",
    "LOCATION": "GEOGRAPHIC_LOCATION",
    "GPE": "GEOGRAPHIC_LOCATION",
    "LOC": "GEOGRAPHIC_LOCATION",
    "EMAIL": "EMAIL",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "URL": "URL",
    "DATE_TIME": "DATE",
    "NRP": "DEMOGRAPHIC",
    "AGE": "AGE",
    "US_SSN": "SSN",
}

# Presidio 默认识别器中的证件/金融/网络类标识符统一归入 ID_NUMBER
PRESIDIO_ID_LIKE_TYPES = {
    "AU_ABN", "AU_ACN", "AU_MEDICARE", "AU_TFN", "CREDIT_CARD", "CRYPTO",
    "IBAN_CODE", "ID", "IN_AADHAAR", "IN_PAN", "IN_PASSPORT",
    "IN_VEHICLE_REGISTRATION", "IN_VOTER", "IP_ADDRESS", "MEDICAL_LICENSE",
    "SG_NRIC_FIN", "UK_NHS", "US_BANK_NUMBER", "US_DRIVER_LICENSE", "US_ITIN",
    "US_PASSPORT",
}


class PresidioDetector:
    """Presidio 默认 AnalyzerEngine 封装（绑定 en_core_web_md）。"""

    version = PRESIDIO_DETECTOR_VERSION

    def __init__(self, model_name: str = PRESIDIO_SPACY_MODEL) -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        import spacy

        self.model_name = model_name
        self.spacy_version = str(spacy.__version__)
        nlp_config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": model_name}],
        }
        self.nlp_engine = NlpEngineProvider(
            nlp_configuration=nlp_config).create_engine()
        self.analyzer = AnalyzerEngine(
            nlp_engine=self.nlp_engine, supported_languages=["en"])
        self.unmapped_type_counts: Dict[str, int] = {}
        self.recognizer_names = sorted(
            {recognizer.name for recognizer in
             self.analyzer.registry.recognizers})
        self.n_recognizers = len(self.recognizer_names)

    @staticmethod
    def _map_type(presidio_type: str) -> Optional[str]:
        if presidio_type in PRESIDIO_TYPE_MAP:
            return PRESIDIO_TYPE_MAP[presidio_type]
        if presidio_type in PRESIDIO_ID_LIKE_TYPES:
            return "ID_NUMBER"
        return None

    def detect(self, text: str) -> List[Detection]:
        if not isinstance(text, str):
            raise ValueError("text 必须是字符串")
        if not text:
            return []
        results = self.analyzer.analyze(text=text, language="en")
        candidates: List[Detection] = []
        for item in results:
            mapped = self._map_type(str(item.entity_type))
            if mapped is None:
                raw = str(item.entity_type)
                self.unmapped_type_counts[raw] = (
                    self.unmapped_type_counts.get(raw, 0) + 1)
                continue
            if mapped == "HOSPITAL":
                raise ValueError("禁止将 ORG/机构映射为 HOSPITAL")
            start, end = int(item.start), int(item.end)
            if not (0 <= start < end <= len(text)):
                continue
            surface = text[start:end]
            if not surface.strip():
                continue
            candidates.append(Detection(
                type=mapped, text=surface, start=start, end=end,
                confidence=float(item.score)))
        ordered = sorted(
            candidates,
            key=lambda det: (PRIORITY.get(det.type, 99), det.start,
                             -(det.end - det.start), -det.confidence))
        accepted: List[Detection] = []
        for candidate in ordered:
            if any(candidate.start < existing.end and
                   candidate.end > existing.start for existing in accepted):
                continue
            accepted.append(candidate)
        accepted.sort(key=lambda det: (det.start, det.end))
        return accepted

    def metadata(self) -> Dict[str, Any]:
        return {
            "detector_version": self.version,
            "nlp_engine": "spacy",
            "spacy_model": self.model_name,
            "spacy_version": self.spacy_version,
            "n_recognizers": self.n_recognition_count(),
            "recognizer_names": list(self.recognizer_names),
            "threshold_policy": "Presidio defaults (not tuned on TAB)",
            "type_map": dict(PRESIDIO_TYPE_MAP),
            "id_like_types": sorted(PRESIDIO_ID_LIKE_TYPES),
            "unmapped_type_counts": dict(self.unmapped_type_counts),
        }

    def n_recognition_count(self) -> int:
        return int(self.n_recognizers)
