import unittest

from tools.evaluate_utility import (map_gold_to_output, score_lenient,
                                    score_strict)

TEXT = "Patient takes furosemide for heart failure."
TERMS = [{"term": "furosemide", "category": "medication",
          "start": 14, "end": 24},
         {"term": "heart failure", "category": "condition",
          "start": 29, "end": 42}]


class UtilityMetricTest(unittest.TestCase):
    def test_strict_requires_exact_boundaries(self):
        gold = [(10, 20, "MEDICATION")]
        self.assertEqual(score_strict([(10, 20, "MEDICATION")], gold)[2], 1.0)
        self.assertEqual(score_strict([(11, 20, "MEDICATION")], gold)[2], 0.0)
        self.assertEqual(score_strict([(10, 20, "LAB")], gold)[2], 0.0)

    def test_lenient_needs_half_coverage(self):
        gold = [(10, 20, "MEDICATION")]
        self.assertGreater(score_lenient([(10, 15, "MEDICATION")], gold)[2], 0.0)
        self.assertEqual(score_lenient([(10, 14, "MEDICATION")], gold)[2], 0.0)
        self.assertEqual(score_lenient([(10, 20, "LAB")], gold)[2], 0.0)

    def test_no_prediction_is_zero(self):
        gold = [(0, 5, "CONDITION")]
        self.assertEqual(score_strict([], gold)[2], 0.0)
        self.assertEqual(score_lenient([], gold)[2], 0.0)

    def test_strict_and_lenient_differ_for_partial_coverage(self):
        # 预测只覆盖 60% 字符：strict 不命中，lenient 命中
        gold = [(29, 42, "CONDITION")]
        predicted = [(29, 36, "CONDITION")]  # 7/13 = 54%
        self.assertEqual(score_strict(predicted, gold)[2], 0.0)
        self.assertGreater(score_lenient(predicted, gold)[2], 0.0)

    def test_gold_mapping_after_length_change(self):
        doc = {"text": TEXT, "clinical_terms": TERMS}
        out = "[NAME] takes furosemide for heart failure."
        mapped, total = map_gold_to_output(doc, out)
        self.assertEqual(total, 2)
        self.assertEqual(len(mapped), 2)
        self.assertEqual(out[mapped[0][0]:mapped[0][1]], "furosemide")
        self.assertEqual(out[mapped[1][0]:mapped[1][1]], "heart failure")

    def test_deleting_clinical_term_lowers_preservation_and_recall(self):
        doc = {"text": TEXT, "clinical_terms": TERMS}
        out = "[NAME] takes [MEDICATION] for heart failure."
        mapped, total = map_gold_to_output(doc, out)
        self.assertEqual(total, 2)
        self.assertEqual(len(mapped), 1)                 # 保留率 0.5
        self.assertAlmostEqual(len(mapped) / total, 0.5)
        predicted = [(mapped[0][0], mapped[0][1], "CONDITION")]
        strict = score_strict(predicted, mapped, total)
        self.assertAlmostEqual(strict[1], 0.5)           # 召回 0.5，不是 1.0

    def test_repeated_term_maps_each_occurrence(self):
        text = ("First review: hypertension noted. "
                "Second review: hypertension controlled.")
        first = text.index("hypertension")
        second = text.index("hypertension", first + 1)
        doc = {"text": text, "clinical_terms": [
            {"term": "hypertension", "category": "condition",
             "start": first, "end": first + len("hypertension")},
            {"term": "hypertension", "category": "condition",
             "start": second, "end": second + len("hypertension")}]}
        out = ("[DATE] review: hypertension noted. "
               "Second review: hypertension controlled.")
        mapped, total = map_gold_to_output(doc, out)
        self.assertEqual(total, 2)
        self.assertEqual(len(mapped), 2)
        # 两次出现都被正确映射，且各自位于对应句子
        self.assertEqual(out[mapped[0][0]:mapped[0][1]], "hypertension")
        self.assertEqual(out[mapped[1][0]:mapped[1][1]], "hypertension")
        self.assertLess(mapped[0][0], mapped[1][0])
        self.assertLess(mapped[0][0], out.index("Second review"))
        self.assertGreater(mapped[1][0], out.index("Second review"))

    def test_phi_replacement_text_not_mapped_as_clinical_gold(self):
        # 临床术语被 PHI 替换覆盖：替换文本即使包含原词，也不得算作保留
        text = "Allergy: aspirin."
        term_start = text.index("aspirin")
        doc = {"text": text, "clinical_terms": [
            {"term": "aspirin", "category": "medication",
             "start": term_start, "end": term_start + len("aspirin")}]}
        out = "Allergy: [aspirin]."          # 替换文本里仍含原词
        mapped, total = map_gold_to_output(doc, out)
        self.assertEqual(total, 1)
        self.assertEqual(mapped, [])          # 不得映射到替换文本上
        predicted = [(term_start, term_start + len("aspirin"), "MEDICATION")]
        self.assertEqual(score_strict(predicted, mapped, total)[2], 0.0)

    def test_removing_only_false_prediction_raises_precision(self):
        gold = [(29, 42, "CONDITION")]
        with_fp = [(29, 42, "CONDITION"), (14, 24, "LAB")]
        without_fp = [(29, 42, "CONDITION")]
        precision_with = score_strict(with_fp, gold)[0]
        precision_without = score_strict(without_fp, gold)[0]
        self.assertGreater(precision_without, precision_with)
        self.assertEqual(score_strict(with_fp, gold)[1], score_strict(without_fp, gold)[1])


if __name__ == "__main__":
    unittest.main()
