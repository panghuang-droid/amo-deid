import json
import os
import unittest

from amo_deid.asq_loader import (ASQ_TYPE_MAP, load_asq, map_entity_type,
                                 summarize)
from amo_deid.config import PolicyConfig
from amo_deid.detector import RuleDetector
from amo_deid.noise import NoiseConfig, inject_noise

ASQ_PATH = os.path.join(os.path.dirname(__file__), os.pardir, "asq_phi.jsonl")


@unittest.skipUnless(os.path.exists(ASQ_PATH), "ASQ-PHI 文件不存在")
class AsqLoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_asq(ASQ_PATH)

    def test_counts(self):
        summary = summarize(self.docs)
        self.assertEqual(summary["records"], 1051)
        self.assertEqual(summary["phi_positive"], 832)
        self.assertEqual(summary["hard_negatives"], 219)
        self.assertEqual(summary["entities"], 2973)

    def test_offsets_and_hard_negative_purity(self):
        for doc in self.docs:
            for item in doc["phi"]:
                self.assertEqual(doc["text"][item["start"]:item["end"]],
                                 item["text"])
                self.assertLess(item["start"], item["end"])
            if doc["is_hard_negative"]:
                self.assertEqual(doc["phi"], [])

    def test_all_thirteen_types_are_mapped(self):
        self.assertEqual(len(ASQ_TYPE_MAP), 13)
        for raw in ASQ_TYPE_MAP:
            if raw == "GEOGRAPHIC_LOCATION":
                self.assertEqual(map_entity_type(raw, "Methodist Hospital")[0],
                                 "HOSPITAL")
                self.assertEqual(map_entity_type(raw, "Springfield")[0],
                                 "GEOGRAPHIC_LOCATION")
            else:
                self.assertTrue(map_entity_type(raw, "x")[0])

    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            map_entity_type("NOT_A_TYPE", "x")

    def test_mapping_types_are_known_to_policy(self):
        config = PolicyConfig()
        for doc in self.docs[:200]:
            for item in doc["phi"]:
                self.assertNotEqual(config.risk_class_of(item["type"]),
                                    "unknown")
                self.assertTrue(config.in_tier_scope(item["type"], __import__(
                    "amo_deid.schema", fromlist=["Tier"]).Tier.L2))

    def test_detector_and_noise_are_reproducible(self):
        detector = RuleDetector()
        noise = NoiseConfig(fp_rate=0.15, fn_rate=0.10, seed=7)
        for doc in self.docs[:50]:
            first = detector.detect(doc["text"])
            second = detector.detect(doc["text"])
            self.assertEqual([(d.type, d.start, d.end) for d in first],
                             [(d.type, d.start, d.end) for d in second])
            noisy_a = inject_noise(doc["doc_id"], doc["text"], first, noise)
            noisy_b = inject_noise(doc["doc_id"], doc["text"], first, noise)
            self.assertEqual([(d.type, d.start, d.end) for d in noisy_a],
                             [(d.type, d.start, d.end) for d in noisy_b])

    def test_source_file_untouched_after_load(self):
        with open(ASQ_PATH, "rb") as handle:
            before = handle.read()
        load_asq(ASQ_PATH, limit=5)
        with open(ASQ_PATH, "rb") as handle:
            after = handle.read()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
