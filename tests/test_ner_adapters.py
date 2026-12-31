import unittest

from amo_deid.ner_adapters import (DEID_LABEL_MAP, IE_LABEL_MAP,
                                   merge_spans, map_deid_label, map_ie_label,
                                   _windows)


class LabelMappingTest(unittest.TestCase):
    def test_all_deid_types_mapped(self):
        for prefix in ("B", "I", "L", "U"):
            for entity in DEID_LABEL_MAP:
                mapped = map_deid_label("{}-{}".format(prefix, entity))
                self.assertIsNotNone(mapped)
                self.assertTrue(mapped["internal"])

    def test_unknown_or_o_label_is_none(self):
        self.assertIsNone(map_deid_label("O"))
        self.assertIsNone(map_deid_label("B-UNKNOWN"))
        self.assertIsNone(map_deid_label("X-PATIENT"))
        self.assertIsNone(map_ie_label("O"))
        self.assertIsNone(map_ie_label("B-Color"))

    def test_clinical_ie_labels(self):
        self.assertEqual(map_ie_label("B-Disease_disorder"), "CONDITION")
        self.assertEqual(map_ie_label("I-Medication"), "MEDICATION")
        self.assertEqual(map_ie_label("B-Lab_value"), "LAB")
        self.assertEqual(len(IE_LABEL_MAP), 20)


class MergeSpansTest(unittest.TestCase):
    def test_same_type_touching_merges(self):
        merged = merge_spans([
            {"start": 0, "end": 5, "type": "NAME", "score": 0.6},
            {"start": 5, "end": 9, "type": "NAME", "score": 0.9},
        ])
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0]["start"], merged[0]["end"]), (0, 9))
        self.assertAlmostEqual(merged[0]["score"], 0.9)

    def test_cross_type_overlap_keeps_longer(self):
        merged = merge_spans([
            {"start": 0, "end": 4, "type": "NAME", "score": 0.9},
            {"start": 2, "end": 12, "type": "HOSPITAL", "score": 0.5},
        ])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["type"], "HOSPITAL")

    def test_invalid_and_out_of_range_dropped(self):
        merged = merge_spans([
            {"start": 5, "end": 5, "type": "NAME", "score": 0.5},
            {"start": -1, "end": 4, "type": "NAME", "score": 0.5},
            {"start": 8, "end": 99, "type": "NAME", "score": 0.5},
        ], text_length=20)
        self.assertEqual(merged, [])

    def test_windows_cover_all_tokens(self):
        offsets = [(i, i + 1) for i in range(1000)]
        windows = _windows(offsets, window=448, stride=64)
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], 1000)
        for (begin, end), (next_begin, _) in zip(windows, windows[1:]):
            self.assertLessEqual(next_begin, end)

    def test_short_text_single_window(self):
        self.assertEqual(_windows([(0, 1)] * 10, 448, 64), [(0, 10)])


if __name__ == "__main__":
    unittest.main()
