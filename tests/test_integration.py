"""端到端集成测试：在全合成开发语料上跑通检测—策略—护栏—评价—日志链路。"""

from __future__ import annotations

import json
import os
import unittest

from amo_deid import (
    DeidEngine,
    PolicyConfig,
    RuleAuditor,
    RuleDetector,
    Tier,
    build_policy,
    evaluate_document,
)

CORPUS = os.path.join("data", "dev", "dev_corpus.jsonl")


def load_docs(split: str = "dev", limit: int = 2):
    if not os.path.exists(CORPUS):
        return []
    docs = []
    with open(CORPUS, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            if doc["split"] == split:
                docs.append(doc)
            if len(docs) >= limit:
                break
    return docs


@unittest.skipUnless(os.path.exists(CORPUS), "合成语料不存在，先运行生成脚本")
class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.docs = load_docs()
        self.assertTrue(self.docs, "开发集为空")
        self.detector = RuleDetector()
        self.engine = DeidEngine(PolicyConfig(max_rounds=3, max_llm_calls=3))

    def _run(self, method, doc):
        policy = build_policy(method, auditor=RuleAuditor())
        detections = self.detector.detect(doc["text"])
        result = self.engine.run_document(
            doc_id=doc["doc_id"], text=doc["text"], detections=detections,
            policy=policy, tier=Tier.L2, policy_name=method,
            split=doc["split"], seed=1)
        gold = {
            "phi": doc["phi"],
            "hard_negatives": doc["hard_negatives"],
            "clinical_terms": doc["clinical_terms"],
        }
        result.metrics.update(
            evaluate_document(doc["text"], result.text_out, gold))
        return result

    def test_amo_deid_not_worse_than_mask_on_this_sample(self):
        for doc in self.docs:
            mask = self._run("fixed_typed_mask", doc)
            amo = self._run("amo_deid", doc)
            self.assertEqual(amo.status, "ok", amo.error)
            self.assertLessEqual(amo.metrics["doc_hard_leak"],
                                 mask.metrics["doc_hard_leak"])
            self.assertGreaterEqual(amo.metrics["clinical_term_recall"],
                                    mask.metrics["clinical_term_recall"])
            self.assertEqual(amo.metrics.get("stop_reason") is not None, True)
            self.assertLessEqual(amo.llm_calls, 3)

    def test_result_record_has_required_fields(self):
        doc = self.docs[0]
        result = self._run("amo_deid", doc)
        record = result.to_public_dict()
        for key in ("doc_id", "method", "split", "tier", "seed",
                    "config_version", "prompt_version", "detector_version",
                    "auditor_version", "rounds", "action_log", "llm_calls",
                    "latency_ms", "status", "metrics"):
            self.assertIn(key, record)
        self.assertNotIn("text_in", record)
        self.assertNotIn("text_out", record)

    def test_action_log_is_traceable(self):
        doc = self.docs[0]
        result = self._run("amo_deid", doc)
        self.assertTrue(result.action_log)
        for action in result.action_log:
            self.assertTrue(action.entity_id)
            self.assertTrue(action.entity_type)
            self.assertIsInstance(action.round_index, int)
            self.assertNotEqual(action.replacement, action.original_text)


if __name__ == "__main__":
    unittest.main()
