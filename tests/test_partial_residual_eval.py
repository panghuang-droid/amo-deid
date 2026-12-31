"""Minimal tests for round 3 document-set aggregation fix.

Run with: python -m unittest tests.test_partial_residual_eval
(or via unittest discover with path). Pure aggregation tests, no API/LLM.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.partial_residual_eval import (  # noqa: E402
    aggregate_document_sets,
    old_buggy_partial_any_count,
    doc_occurrence_identity_check,
)


class TestAggregationFix(unittest.TestCase):
    def test_four_document_states(self):
        docs = {"d_full", "d_part", "d_both", "d_none"}
        res = aggregate_document_sets(
            docs,
            full_docs={"d_full", "d_both"},
            partial_docs={"d_part", "d_both"})
        self.assertEqual(res["full_only_set"], ["d_full"])
        self.assertEqual(res["partial_only_set"], ["d_part"])
        self.assertEqual(res["both_set"], ["d_both"])
        self.assertEqual(res["neither_set"], ["d_none"])
        self.assertEqual(res["counts"]["full-only"], 1)
        self.assertEqual(res["counts"]["partial-only"], 1)
        self.assertEqual(res["counts"]["both"], 1)
        self.assertEqual(res["counts"]["neither"], 1)
        self.assertEqual(res["counts"]["full"], 2)
        self.assertEqual(res["counts"]["partial"], 2)
        self.assertEqual(res["counts"]["any"], 3)
        self.assertTrue(all(res["identities"].values()))

    def test_regression_full_docs_can_exceed_erroneous_any(self):
        # 5 full-only docs + 1 partial-only doc: old buggy aggregation put
        # any only on the partial branch, yielding any=1 < full=5.
        docs = {f"f{i}" for i in range(5)} | {"p0"}
        full = {f"f{i}" for i in range(5)}
        partial = {"p0"}
        self.assertEqual(old_buggy_partial_any_count(full, partial), 1)
        self.assertLess(old_buggy_partial_any_count(full, partial), len(full))
        res = aggregate_document_sets(docs, full, partial)
        self.assertEqual(res["counts"]["full-only"], 5)
        self.assertEqual(res["counts"]["partial-only"], 1)
        self.assertEqual(res["counts"]["both"], 0)
        self.assertEqual(res["counts"]["neither"], 0)
        self.assertEqual(res["counts"]["any"], 6)
        self.assertGreaterEqual(res["counts"]["any"], res["counts"]["full"])
        self.assertTrue(all(res["identities"].values()))

    def test_audit_conflict_scenarios(self):
        # test100 AMO pattern: full=14, partial doc union=98, overlap=14.
        docs = {f"d{i}" for i in range(100)}
        full = {f"d{i}" for i in range(14)}
        partial = set(full) | {f"d{i}" for i in range(14, 98)}
        res = aggregate_document_sets(docs, full, partial)
        self.assertEqual(res["counts"]["full-only"], 0)
        self.assertEqual(res["counts"]["partial-only"], 84)
        self.assertEqual(res["counts"]["both"], 14)
        self.assertEqual(res["counts"]["neither"], 2)
        self.assertEqual(res["counts"]["any"], 98)
        self.assertEqual(old_buggy_partial_any_count(full, partial), 98)
        self.assertNotEqual(old_buggy_partial_any_count(full, partial),
                            res["counts"]["partial-only"])
        # test100 fixed pattern: full=46, partial flag=100, overlap=46.
        full_f = {f"d{i}" for i in range(46)}
        res_f = aggregate_document_sets(docs, full_f, docs)
        self.assertEqual(res_f["counts"]["full-only"], 0)
        self.assertEqual(res_f["counts"]["partial-only"], 54)
        self.assertEqual(res_f["counts"]["both"], 46)
        self.assertEqual(res_f["counts"]["any"], 100)
        self.assertTrue(all(res_f["identities"].values()))

    def test_asq_fixed_any_must_include_full(self):
        # ASQ fixed pattern: full=780, partial=139, overlap=98.
        docs = {f"a{i}" for i in range(1051)}
        full = {f"a{i}" for i in range(780)}
        partial = {f"a{i}" for i in range(98)} | {
            f"a{i}" for i in range(780, 821)}
        res = aggregate_document_sets(docs, full, partial)
        self.assertEqual(res["counts"]["full-only"], 682)
        self.assertEqual(res["counts"]["partial-only"], 41)
        self.assertEqual(res["counts"]["both"], 98)
        self.assertEqual(res["counts"]["neither"], 230)
        self.assertEqual(res["counts"]["any"], 821)
        self.assertGreater(res["counts"]["any"], res["counts"]["full"])
        self.assertTrue(all(res["identities"].values()))

    def test_occurrence_level_any_identity(self):
        self.assertTrue(doc_occurrence_identity_check(
            {"full_occ": 3, "partial_occ": 2, "any_occ": 5}))
        self.assertFalse(doc_occurrence_identity_check(
            {"full_occ": 3, "partial_occ": 2, "any_occ": 2}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
