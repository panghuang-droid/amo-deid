"""合成语料生成器测试：金标准偏移、划分隔离、模板覆盖。"""

from __future__ import annotations

import unittest

from tools.generate_dev_corpus import (
    HOLDOUT_TEMPLATES,
    SHARED_TEMPLATES,
    generate,
)


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = generate(40, seed=11)

    def test_gold_offsets_are_exact(self):
        for doc in self.docs:
            text = doc["text"]
            for item in doc["phi"]:
                self.assertEqual(
                    text[item["start"]:item["end"]], item["text"])
            for item in doc["hard_negatives"]:
                self.assertEqual(
                    text[item["start"]:item["end"]], item["text"])
            for item in doc["clinical_terms"]:
                self.assertEqual(
                    text[item["start"]:item["end"]], item["term"])

    def test_splits_isolated_by_virtual_patient(self):
        seen = {}
        for doc in self.docs:
            seen.setdefault(doc["vp_id"], set()).add(doc["split"])
        for vp_id, splits in seen.items():
            self.assertEqual(len(splits), 1, "{} 跨划分 {}".format(vp_id, splits))

    def test_holdout_templates_only_in_test(self):
        for doc in self.docs:
            if doc["template"] in HOLDOUT_TEMPLATES:
                self.assertEqual(doc["split"], "test")

    def test_shared_templates_used(self):
        used = {doc["template"] for doc in self.docs}
        self.assertTrue(used & set(SHARED_TEMPLATES))

    def test_required_coverage(self):
        types = {item["type"] for doc in self.docs for item in doc["phi"]}
        for required in ("NAME", "MRN", "DATE", "AGE", "OCCUPATION",
                         "GEOGRAPHIC_LOCATION", "HOSPITAL", "ZIP",
                         "ADDRESS", "PHONE", "EMAIL"):
            self.assertIn(required, types)
        self.assertTrue(any(doc["hard_negatives"] for doc in self.docs))
        self.assertTrue(any(doc["clinical_terms"] for doc in self.docs))

    def test_repeated_and_nested_entities_present(self):
        repeated = 0
        nested = 0
        for doc in self.docs:
            names = [item["text"] for item in doc["phi"]
                     if item["type"] == "NAME"]
            if len(names) != len(set(names)):
                repeated += 1
            nested += sum(1 for item in doc["phi"] if item.get("nested"))
        self.assertGreater(repeated, 0)
        self.assertGreater(nested, 0)

    def test_deterministic_generation(self):
        again = generate(40, seed=11)
        self.assertEqual([d["text"] for d in self.docs],
                         [d["text"] for d in again])

    def test_hard_strata_are_labelled_and_valid(self):
        docs = generate(60, seed=5, hard_ratio=1.0)
        strata = {doc["stratum"] for doc in docs}
        self.assertEqual(len(strata), 8, strata)
        for doc in docs:
            self.assertEqual(doc["difficulty"], "hard")
            text = doc["text"]
            for item in doc["phi"]:
                self.assertEqual(
                    text[item["start"]:item["end"]], item["text"])
            for item in doc["hard_negatives"]:
                self.assertEqual(
                    text[item["start"]:item["end"]], item["text"])
        self.assertTrue(all(doc["hard_negatives"] for doc in docs
                            if doc["stratum"] in ("hard_homograph",
                                                  "hard_abbrev_conflict",
                                                  "hard_date_numeric")))

    def test_mixed_corpus_has_both_difficulties(self):
        docs = generate(120, seed=9, hard_ratio=0.5)
        levels = {doc["difficulty"] for doc in docs}
        self.assertEqual(levels, {"normal", "hard"})
        # 困难样本仍需按虚拟患者隔离划分
        by_vp = {}
        for doc in docs:
            by_vp.setdefault(doc["vp_id"], set()).add(doc["split"])
        self.assertTrue(all(len(v) == 1 for v in by_vp.values()))


if __name__ == "__main__":
    unittest.main()
