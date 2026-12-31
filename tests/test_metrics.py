"""评价指标单元测试。"""

from __future__ import annotations

import unittest

from amo_deid.metrics import (
    aggregate,
    compare_methods,
    evaluate_document,
    precision_recall_f1,
    wilson_interval,
)

TEXT_IN = ("Anna Novak has type 2 diabetes mellitus and takes metformin. "
           "Blood pressure was 140/90 on arrival.")

GOLD = {
    "phi": [{"type": "NAME", "text": "Anna Novak", "start": 0, "end": 10}],
    "hard_negatives": [{"text": "140/90", "start": 84, "end": 90}],
    "clinical_terms": [
        {"term": "type 2 diabetes mellitus", "category": "condition",
         "start": 15, "end": 39},
        {"term": "metformin", "category": "medication",
         "start": 50, "end": 59},
    ],
}


class DocumentMetricTest(unittest.TestCase):
    def test_masked_output_has_no_leak(self):
        text_out = TEXT_IN.replace("Anna Novak", "[NAME]")
        metrics = evaluate_document(TEXT_IN, text_out, GOLD)
        self.assertEqual(metrics["doc_hard_leak"], 0.0)
        self.assertEqual(metrics["direct_residual_rate"], 0.0)
        self.assertEqual(metrics["clinical_term_recall"], 1.0)
        self.assertAlmostEqual(metrics["ie_f1"], 1.0)
        self.assertEqual(metrics["hard_negative_alteration_rate"], 0.0)

    def test_preserved_name_counts_as_leak(self):
        metrics = evaluate_document(TEXT_IN, TEXT_IN, GOLD)
        self.assertEqual(metrics["doc_hard_leak"], 1.0)
        self.assertEqual(metrics["direct_residual_rate"], 1.0)

    def test_hard_negative_masking_detected(self):
        text_out = TEXT_IN.replace("Anna Novak", "[NAME]").replace(
            "140/90", "[NUMBER]")
        metrics = evaluate_document(TEXT_IN, text_out, GOLD)
        self.assertEqual(metrics["hard_negative_alteration_rate"], 1.0)

    def test_clinical_loss_reduces_utility(self):
        text_out = ("[NAME] has [CONDITION] and takes [MEDICATION]. "
                    "Blood pressure was 140/90 on arrival.")
        metrics = evaluate_document(TEXT_IN, text_out, GOLD)
        self.assertEqual(metrics["clinical_term_recall"], 0.0)
        self.assertEqual(metrics["ie_f1"], 0.0)
        self.assertAlmostEqual(metrics["ie_f1_original"], 1.0)

    def test_short_surfaces_excluded_from_leak_count(self):
        gold = {"phi": [{"type": "NAME", "text": "MS", "start": 0, "end": 2}],
                "hard_negatives": [], "clinical_terms": []}
        metrics = evaluate_document("MS relapse noted.", "MS relapse noted.",
                                    gold)
        self.assertEqual(metrics["n_direct_gold"], 0)
        self.assertEqual(metrics["doc_hard_leak"], 0.0)


class ScoreHelpersTest(unittest.TestCase):
    def test_precision_recall_f1(self):
        scores = precision_recall_f1({"a", "b"}, {"b", "c"})
        self.assertAlmostEqual(scores["precision"], 0.5)
        self.assertAlmostEqual(scores["recall"], 0.5)
        self.assertAlmostEqual(scores["f1"], 0.5)

    def test_empty_sets_give_perfect_score(self):
        self.assertEqual(precision_recall_f1(set(), set())["f1"], 1.0)

    def test_wilson_interval_bounds(self):
        low, high = wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertLessEqual(high, 1.0)
        low, high = wilson_interval(10, 10)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)

    def test_aggregate_and_compare(self):
        records = [
            {"method": "a", "status": "ok", "llm_calls": 0, "latency_ms": 1.0,
             "metrics": {"doc_hard_leak": 1.0, "ie_f1": 0.5,
                         "guardrail_blocked": 0}},
            {"method": "a", "status": "ok", "llm_calls": 0, "latency_ms": 3.0,
             "metrics": {"doc_hard_leak": 1.0, "ie_f1": 0.7,
                         "guardrail_blocked": 2}},
            {"method": "b", "status": "ok", "llm_calls": 1, "latency_ms": 5.0,
             "metrics": {"doc_hard_leak": 0.0, "ie_f1": 0.9,
                         "guardrail_blocked": 0}},
            {"method": "b", "status": "ok", "llm_calls": 1, "latency_ms": 5.0,
             "metrics": {"doc_hard_leak": 0.0, "ie_f1": 1.0,
                         "guardrail_blocked": 0}},
        ]
        summary = aggregate(records)
        self.assertEqual(summary["a"]["n_docs"], 2)
        self.assertAlmostEqual(summary["a"]["doc_hard_leak_rate"], 1.0)
        self.assertAlmostEqual(summary["a"]["ie_f1_mean"], 0.6)
        self.assertEqual(summary["a"]["blocked_actions_total"], 2)
        self.assertAlmostEqual(summary["b"]["doc_hard_leak_rate"], 0.0)
        self.assertAlmostEqual(summary["b"]["llm_calls_mean"], 1.0)

        diffs = compare_methods(summary, "a", "b")
        self.assertAlmostEqual(diffs["doc_hard_leak_rate"]["delta"], -1.0)
        self.assertAlmostEqual(diffs["ie_f1_mean"]["delta"], 0.35)


if __name__ == "__main__":
    unittest.main()
