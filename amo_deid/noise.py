"""检测噪声注入：模拟真实 NER 的漏检与误检（冻结后由所有方法共享）。

用途：在"端到端轨道"上检验策略对检测错误的鲁棒性。
约束：
- 噪声由 doc_id + 实体序号确定性生成，可复现；
- 误检位置由**文本正则**独立产生，不读取金标准；
- 注入后的检测结果冻结保存，所有方法必须使用同一份。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List, Sequence

from .detector import Detection

# 形似标识符、真实场景常被 NER 误判的片段（与金标准无关的正则）
_FP_PATTERNS = [
    (re.compile(r"\b\d{2,3}/\d{2,3}\b"), "ID_NUMBER"),
    (re.compile(r"\bCOVID-\d{1,2}\b"), "ID_NUMBER"),
    (re.compile(r"\bstage\s+\d\b"), "ID_NUMBER"),
    (re.compile(r"\bvitamin\s+B\d{1,2}\b"), "ID_NUMBER"),
    (re.compile(r"\bsepsis-\d\b"), "ID_NUMBER"),
    (re.compile(r"\broom\s+\d{1,3}\b"), "ID_NUMBER"),
    (re.compile(r"\bfraction\s+\d{1,2}\b"), "ID_NUMBER"),
]


@dataclass
class NoiseConfig:
    fp_rate: float = 0.0
    fn_rate: float = 0.0
    seed: int = 0

    def validate(self) -> None:
        if not 0.0 <= self.fp_rate <= 1.0:
            raise ValueError("fp_rate 必须在 [0,1]")
        if not 0.0 <= self.fn_rate <= 1.0:
            raise ValueError("fn_rate 必须在 [0,1]")


def _uniform(doc_id: str, key: str, seed: int) -> float:
    digest = hashlib.sha256(
        "{}|{}|{}".format(seed, doc_id, key).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def injected_fp_spans(
    doc_id: str,
    text: str,
    detections: Sequence[Detection],
    config: NoiseConfig,
) -> List[Detection]:
    """返回会被注入的误检片段（不修改输入），供评价覆盖统计使用。"""
    config.validate()
    if config.fp_rate == 0.0:
        return []
    kept: List[Detection] = []
    for detection in detections:
        if config.fn_rate and _uniform(
                doc_id, "fn:{}".format(detection.start),
                config.seed) < config.fn_rate:
            continue
        kept.append(detection)
    return _fp_detections(doc_id, text, kept, config)


def _fp_detections(doc_id: str, text: str,
                   kept: Sequence[Detection],
                   config: NoiseConfig) -> List[Detection]:
    added: List[Detection] = []
    for pattern, entity_type in _FP_PATTERNS:
        for match in pattern.finditer(text):
            token = "fp:{}".format(match.start())
            if _uniform(doc_id, token, config.seed) >= config.fp_rate:
                continue
            if any(det.start < match.end() and det.end > match.start()
                   for det in kept):
                continue
            added.append(Detection(
                entity_type, text[match.start():match.end()],
                match.start(), match.end(), confidence=0.55))
    return added


def inject_noise(
    doc_id: str,
    text: str,
    detections: Sequence[Detection],
    config: NoiseConfig,
) -> List[Detection]:
    """按配置丢弃（漏检）与新增（误检）检测结果。"""
    config.validate()
    if config.fp_rate == 0.0 and config.fn_rate == 0.0:
        return list(detections)

    kept: List[Detection] = []
    for index, detection in enumerate(detections):
        if config.fn_rate and _uniform(
                doc_id, "fn:{}".format(detection.start), config.seed) < config.fn_rate:
            continue
        kept.append(detection)

    if config.fp_rate:
        kept.extend(_fp_detections(doc_id, text, kept, config))

    kept.sort(key=lambda d: (d.start, d.end))
    return kept
