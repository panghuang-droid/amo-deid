"""spans.py 单元测试：编辑应用、偏移重定位、锚点回退、区间工具。"""

from __future__ import annotations

import unittest

from amo_deid.schema import SensitiveEntity
from amo_deid.spans import (
    Edit,
    anchor_context,
    apply_edits,
    locate_by_anchor,
    map_offset,
    merge_entity_spans,
    non_entity_segments,
    relocate_entities,
    verify_entities,
)


def entity(entity_id: str, text: str, start: int, source_text: str) -> SensitiveEntity:
    end = start + len(text)
    left, right = anchor_context(source_text, start, end)
    return SensitiveEntity(
        entity_id=entity_id, type="NAME", text=text,
        start=start, end=end, left_anchor=left, right_anchor=right)


class ApplyEditsTest(unittest.TestCase):
    def test_single_edit(self):
        report = apply_edits("abcdef", [Edit(1, 3, "XY")])
        self.assertEqual(report.errors, [])
        self.assertEqual(report.text, "aXYdef")
        self.assertEqual(report.applied, 1)

    def test_multiple_edits_applied_right_to_left(self):
        report = apply_edits(
            "abcdef", [Edit(0, 1, "AA"), Edit(4, 6, "Z")])
        self.assertEqual(report.text, "AAbcdZ")

    def test_overlapping_edits_rejected_without_partial_write(self):
        report = apply_edits("abcdef", [Edit(0, 3, "X"), Edit(2, 4, "Y")])
        self.assertTrue(report.errors)
        self.assertEqual(report.text, "abcdef")
        self.assertEqual(report.applied, 0)

    def test_out_of_bounds_rejected(self):
        report = apply_edits("abc", [Edit(0, 10, "X")])
        self.assertTrue(report.errors)
        self.assertEqual(report.text, "abc")

    def test_empty_range_rejected(self):
        with self.assertRaises(ValueError):
            Edit(2, 2, "X")

    def test_adjacent_edits_allowed(self):
        report = apply_edits("abcdef", [Edit(0, 2, "XX"), Edit(2, 4, "YY")])
        self.assertEqual(report.errors, [])
        self.assertEqual(report.text, "XXYYef")

    def test_unicode_replacement(self):
        report = apply_edits("名字 here", [Edit(0, 2, "[NAME]")])
        self.assertEqual(report.text, "[NAME] here")


class MapOffsetTest(unittest.TestCase):
    def test_shift_after_longer_replacement(self):
        edits = [Edit(1, 3, "LONGER")]
        self.assertEqual(map_offset(4, edits), 8)
        self.assertEqual(map_offset(0, edits), 0)

    def test_offset_inside_edit_returns_none(self):
        edits = [Edit(2, 6, "X")]
        self.assertIsNone(map_offset(4, edits))

    def test_boundary_conditions(self):
        edits = [Edit(5, 10, "AA")]
        self.assertEqual(map_offset(5, edits), 5)
        self.assertEqual(map_offset(10, edits), 7)


class RelocateTest(unittest.TestCase):
    def test_offsets_updated_and_surface_preserved(self):
        original = "Patient Anna Novak visited Methodist Hospital."
        first = entity("e1", "Anna Novak", original.index("Anna Novak"), original)
        second = entity("e2", "Methodist Hospital",
                        original.index("Methodist Hospital"), original)
        new_text = original.replace("Anna Novak", "[NAME]")
        relocated, warnings = relocate_entities(
            original, new_text, [first, second],
            [Edit(first.start, first.end, "[NAME]", "e1")])
        self.assertEqual(warnings, [])
        self.assertEqual(len(relocated), 1)
        survivor = relocated[0]
        self.assertEqual(survivor.entity_id, "e2")
        self.assertEqual(new_text[survivor.start:survivor.end],
                         "Methodist Hospital")

    def test_anchor_fallback_when_text_shifted_by_external_edit(self):
        original = "Prior note: Anna Novak. Contact: Anna Novak again."
        target = entity("e1", "Anna Novak", original.rindex("Anna Novak"),
                        original)
        # 模拟上游把第一处姓名改掉，导致目标实体的期望偏移失效
        new_text = original.replace("Anna Novak", "[NAME]", 1)
        target.start -= 4  # 人为制造偏移错误
        target.end -= 4
        relocated, warnings = relocate_entities(
            original, new_text, [target],
            [Edit(original.index("Anna Novak"),
                  original.index("Anna Novak") + len("Anna Novak"),
                  "[NAME]", "e_other")])
        self.assertEqual(warnings, [])
        self.assertEqual(len(relocated), 1)
        survivor = relocated[0]
        self.assertEqual(new_text[survivor.start:survivor.end], "Anna Novak")

    def test_missing_surface_marks_stale(self):
        original = "Anna Novak is here."
        target = entity("e1", "Anna Novak", 0, original)
        new_text = "[NAME] is here."
        relocated, warnings = relocate_entities(
            original, new_text, [target],
            [Edit(0, len("Anna Novak"), "[NAME]", "e_other")])
        self.assertEqual(len(relocated), 1)
        self.assertTrue(relocated[0].stale)
        self.assertTrue(warnings)

    def test_verify_entities_detects_mismatch(self):
        text = "Anna Novak is here."
        target = entity("e1", "Anna Novak", 0, text)
        self.assertEqual(verify_entities(text, [target]), [])
        broken = entity("e1", "Anna Novak", 0, text)
        broken.text = "Someone Else"
        self.assertTrue(verify_entities(text, [broken]))


class LocateByAnchorTest(unittest.TestCase):
    def test_nearest_occurrence_preferred(self):
        text = "Anna Novak said hi. Later Anna Novak left."
        result = locate_by_anchor(text, "Anna Novak", 35)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], text.rindex("Anna Novak"))
        self.assertEqual(result[1], text.rindex("Anna Novak") +
                         len("Anna Novak"))

    def test_returns_none_when_absent(self):
        self.assertIsNone(locate_by_anchor("nothing here", "Anna Novak", 0))


class SpanUtilitiesTest(unittest.TestCase):
    def test_merge_overlapping(self):
        self.assertEqual(
            merge_entity_spans([(0, 3), (2, 6), (10, 12)]),
            [(0, 6), (10, 12)])

    def test_non_entity_segments(self):
        self.assertEqual(
            non_entity_segments(20, [(5, 10)]), [(0, 5), (10, 20)])

    def test_non_entity_segments_full_cover(self):
        self.assertEqual(non_entity_segments(10, [(0, 10)]), [])


if __name__ == "__main__":
    unittest.main()
