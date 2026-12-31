"""文本编辑与偏移重定位。

多轮改写后**禁止**继续使用旧字符偏移。本模块负责：
1. 以非重叠的方式把若干编辑应用到文本（从后往前，保证偏移稳定）；
2. 对未被编辑的实体平移偏移，并逐条校验 ``text[start:end] == entity.text``；
3. 校验失败时使用左右锚点重新定位；仍失败则标记 ``stale``，由上层记录告警。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .schema import SensitiveEntity


@dataclass
class Edit:
    start: int
    end: int
    replacement: str
    entity_id: str = ""

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("编辑起点不能为负：{}".format(self.start))
        if self.end <= self.start:
            raise ValueError(
                "编辑区间必须非空：start={} end={}".format(self.start, self.end))
        if not isinstance(self.replacement, str):
            raise ValueError("替换内容必须是字符串")


@dataclass
class ApplyReport:
    text: str
    applied: int
    errors: List[str]
    warnings: List[str]


def anchor_context(text: str, start: int, end: int,
                   width: int = 12) -> Tuple[str, str]:
    return text[max(0, start - width):start], text[end:end + width]


def _check_non_overlapping(edits: Sequence[Edit]) -> List[str]:
    errors: List[str] = []
    ordered = sorted(edits, key=lambda e: (e.start, e.end))
    for previous, current in zip(ordered, ordered[1:]):
        if current.start < previous.end:
            errors.append(
                "编辑区间重叠：({},{}) 与 ({},{})".format(
                    previous.start, previous.end, current.start, current.end))
    return errors


def apply_edits(text: str, edits: Sequence[Edit]) -> ApplyReport:
    """应用编辑并返回新文本。区间重叠属于编程错误，直接拒绝整批编辑。"""
    errors = _check_non_overlapping(edits)
    for edit in edits:
        if edit.end > len(text):
            errors.append(
                "编辑越界：end={} 超出文本长度 {}".format(edit.end, len(text)))
    if errors:
        return ApplyReport(text=text, applied=0, errors=errors, warnings=[])

    new_text = text
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        new_text = (
            new_text[:edit.start] + edit.replacement + new_text[edit.end:])
    return ApplyReport(text=new_text, applied=len(edits), errors=[], warnings=[])


def map_offset(position: int, edits: Sequence[Edit]) -> Optional[int]:
    """把旧文本中的偏移映射到新文本；若落在编辑区间内部则返回 None。"""
    delta = 0
    for edit in sorted(edits, key=lambda e: e.start):
        if edit.end <= position:
            delta += len(edit.replacement) - (edit.end - edit.start)
        elif edit.start < position < edit.end:
            return None
        else:
            break
    return position + delta


def locate_by_anchor(text: str, surface: str, expected: int,
                     left_anchor: str = "", right_anchor: str = "",
                     window: int = 120) -> Optional[Tuple[int, int]]:
    """在 ``expected`` 附近重新定位表面形式；返回最优 (start, end)。"""
    if not surface:
        return None
    candidates: List[Tuple[float, int, int]] = []
    start = 0
    while True:
        index = text.find(surface, start)
        if index < 0:
            break
        end = index + len(surface)
        score = abs(index - expected)
        if left_anchor and text[max(0, index - len(left_anchor)):index] == left_anchor:
            score -= 40
        if right_anchor and text[end:end + len(right_anchor)] == right_anchor:
            score -= 40
        if abs(index - expected) <= window:
            candidates.append((score, index, end))
        start = index + 1
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, best_start, best_end = candidates[0]
    return best_start, best_end


def relocate_entities(
    old_text: str,
    new_text: str,
    entities: Sequence[SensitiveEntity],
    edits: Sequence[Edit],
) -> Tuple[List[SensitiveEntity], List[str]]:
    """按编辑结果重算所有实体偏移，返回 (实体, 告警)。"""
    warnings: List[str] = []
    edited_ids = {edit.entity_id for edit in edits if edit.entity_id}
    result: List[SensitiveEntity] = []

    for entity in entities:
        if entity.entity_id in edited_ids or entity.handled:
            continue
        if entity.stale:
            result.append(entity)
            continue

        start = map_offset(entity.start, edits)
        end = map_offset(entity.end, edits)
        if start is None or end is None:
            # 理论上不应发生：实体与编辑区间部分重叠。
            warnings.append(
                "实体 {} 与编辑区间重叠，已标记 stale".format(entity.entity_id))
            entity.stale = True
            result.append(entity)
            continue

        if new_text[start:end] != entity.text:
            relocated = locate_by_anchor(
                new_text, entity.text, start,
                entity.left_anchor, entity.right_anchor)
            if relocated is None:
                warnings.append(
                    "实体 {} 无法在新文本中重新定位，已标记 stale".format(
                        entity.entity_id))
                entity.stale = True
                result.append(entity)
                continue
            start, end = relocated

        entity.start, entity.end = start, end
        entity.left_anchor, entity.right_anchor = anchor_context(
            new_text, start, end)
        result.append(entity)

    return result, warnings


def verify_entities(text: str, entities: Sequence[SensitiveEntity]) -> List[str]:
    """校验全部非 stale 实体的偏移与表面形式一致。"""
    problems: List[str] = []
    for entity in entities:
        if entity.stale:
            continue
        if entity.end > len(text):
            problems.append("实体 {} 越界".format(entity.entity_id))
            continue
        if text[entity.start:entity.end] != entity.text:
            problems.append(
                "实体 {} 偏移内容不一致：{!r} != {!r}".format(
                    entity.entity_id,
                    text[entity.start:entity.end], entity.text))
    return problems


def merge_entity_spans(
    spans: Sequence[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """合并相邻/重叠区间，供嵌套实体处理与覆盖率统计使用。"""
    if not spans:
        return []
    ordered = sorted(spans)
    merged: List[Tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def non_entity_segments(
    text_length: int, spans: Sequence[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """返回实体区间之外的文本片段，用于过度脱敏统计。"""
    segments: List[Tuple[int, int]] = []
    cursor = 0
    for start, end in merge_entity_spans(spans):
        if start > cursor:
            segments.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < text_length:
        segments.append((cursor, text_length))
    return segments
