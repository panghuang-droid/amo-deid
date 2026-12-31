import unittest

from amo_deid.pipeline import _OriginalSpanTracker
from amo_deid.spans import Edit


class OriginalSpanTrackerTest(unittest.TestCase):
    def test_round_one_and_two_map_back_to_original(self):
        text = "Mr John Smith lives in Warsaw."
        tracker = _OriginalSpanTracker(len(text))
        name_start = text.index("Mr John Smith")
        name_end = name_start + len("Mr John Smith")
        loc_start = text.index("Warsaw")
        loc_end = loc_start + len("Warsaw")
        edit1 = Edit(name_start, name_end, "[NAME]", "e1")
        tracker.update(text, [edit1])
        self.assertEqual(tracker.merged_masked_ranges(), [[name_start, name_end]])
        new_text = text[:name_start] + "[NAME]" + text[name_end:]
        new_loc_start = new_text.index("Warsaw")
        new_loc_end = new_loc_start + len("Warsaw")
        edit2 = Edit(new_loc_start, new_loc_end, "[LOCATION]", "e2")
        tracker.update(new_text, [edit2])
        self.assertEqual(
            tracker.merged_masked_ranges(),
            [[name_start, name_end], [loc_start, loc_end]])

    def test_keep_like_noop_edit_is_not_masked(self):
        text = "John lives in Warsaw."
        tracker = _OriginalSpanTracker(len(text))
        start = text.index("John")
        edit = Edit(start, start + 4, "John", "e1")
        tracker.update(text, [edit])
        self.assertEqual(tracker.merged_masked_ranges(), [])

    def test_original_span_covering_multiple_segments(self):
        text = "abcdefghij"
        tracker = _OriginalSpanTracker(len(text))
        # replace b..d -> X, now text = aXefghij
        tracker.update(text, [Edit(1, 4, "X", "e1")])
        current = "aXefghij"
        # replace Xef (current 1..4) -> Y: original mapped part is e..f? wait
        # current segments: 'a'->orig0..1, 'X'->none, 'efghij'->orig4..10
        tracker.update(current, [Edit(1, 4, "Y", "e2")])
        # 相邻的原始区间合并为 [[1, 6]]
        self.assertEqual(tracker.merged_masked_ranges(), [[1, 6]])

    def test_empty_text(self):
        tracker = _OriginalSpanTracker(0)
        self.assertEqual(tracker.merged_masked_ranges(), [])


if __name__ == "__main__":
    unittest.main()
