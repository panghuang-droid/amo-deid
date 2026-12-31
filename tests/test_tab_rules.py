import json
import os
import tempfile
import unittest

from amo_deid.tab_detector import (TAB_RULE_DETECTOR_VERSION,
                                   TabRuleDetector,
                                   detections_to_masked_spans)
from amo_deid.tab_loader import load_tab
from amo_deid.tab_official_eval import (TabOfficialEvaluator,
                                        load_official_evaluation_module)

DEV_PATH = os.path.join("data", "TAB_repo", "echr_dev.json")
REPO_DIR = os.path.join("data", "TAB_repo")


class TabRuleDetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = TabRuleDetector()

    def test_version_and_empty_input(self):
        self.assertEqual(TAB_RULE_DETECTOR_VERSION, "tab-rule-detector-v1")
        self.assertEqual(self.detector.detect(""), [])
        with self.assertRaises(ValueError):
            self.detector.detect(None)

    def test_offsets_types_and_non_overlap(self):
        text = ("Mr John Smith emailed john@example.com on 12 March 2003 "
                "about application no. 40593/04 in Warsaw, Poland.")
        detections = self.detector.detect(text)
        self.assertTrue(detections)
        by_type = {}
        for det in detections:
            self.assertEqual(text[det.start:det.end], det.text)
            self.assertLess(det.start, det.end)
            self.assertGreaterEqual(det.start, 0)
            self.assertLessEqual(det.end, len(text))
            by_type.setdefault(det.type, []).append(det.text)
        self.assertIn("Mr John Smith", by_type.get("NAME", []))
        self.assertIn("john@example.com", by_type.get("EMAIL", []))
        self.assertIn("12 March 2003", by_type.get("DATE", []))
        self.assertIn("40593/04", by_type.get("ID_NUMBER", []))
        self.assertIn("Warsaw", by_type.get("GEOGRAPHIC_LOCATION", []))
        self.assertIn("Poland", by_type.get("GEOGRAPHIC_LOCATION", []))
        ordered = sorted(detections, key=lambda d: (d.start, d.end))
        for left, right in zip(ordered, ordered[1:]):
            self.assertLessEqual(left.end, right.start)
        self.assertEqual(
            [(d.type, d.start, d.end) for d in detections],
            [(d.type, d.start, d.end) for d in self.detector.detect(text)])

    def test_unicode_apostrophe_and_titles(self):
        text = "Mr O'Brien met Professor Åström in Kraków on 3 May 2005."
        detections = self.detector.detect(text)
        spans = [(d.type, d.text) for d in detections]
        texts = [item[1] for item in spans]
        self.assertTrue(any("O'Brien" in item for item in texts), spans)
        self.assertIn("3 May 2005", texts)
        self.assertIn("Kraków", texts)
        for det in detections:
            self.assertEqual(text[det.start:det.end], det.text)

    def test_overlap_priority_date_before_identifier(self):
        text = "hearing on 12/03/2003 and application 40593/04"
        detections = self.detector.detect(text)
        types = {d.type: d.text for d in detections}
        self.assertEqual(types.get("DATE"), "12/03/2003")
        self.assertEqual(types.get("ID_NUMBER"), "40593/04")
        self.assertEqual(len(detections), len(set(
            (d.start, d.end) for d in detections)))
        for left in detections:
            for right in detections:
                if left is right:
                    continue
                self.assertFalse(
                    left.start < right.end and left.end > right.start)

    def test_address_organization_age_and_nationality(self):
        text = ("The Ministry of Justice and the European Court of Human "
                "Rights heard a Polish 40 years old applicant living at "
                "12 Main Street, Warsaw.")
        detections = self.detector.detect(text)
        by_type = {}
        for det in detections:
            by_type.setdefault(det.type, []).append(det.text)
            self.assertEqual(text[det.start:det.end], det.text)
        self.assertTrue(any("Ministry of Justice" in item
                            for item in by_type.get("ORGANIZATION", [])))
        self.assertTrue(any("Court" in item
                            for item in by_type.get("ORGANIZATION", [])))
        self.assertTrue(any("Polish" in item
                            for item in by_type.get("DEMOGRAPHIC", [])))
        self.assertTrue(any("40 years old" in item
                            for item in by_type.get("AGE", [])))
        self.assertTrue(any("12 Main Street" in item
                            for item in by_type.get("ADDRESS", [])))
        # 机构名不得被标成 HOSPITAL（通用组织规则）
        self.assertNotIn("HOSPITAL", by_type)

    @unittest.skipUnless(os.path.exists(DEV_PATH), "TAB dev 文件不存在")
    def test_detector_on_real_tab_text_is_valid_and_reproducible(self):
        docs = load_tab(DEV_PATH, limit=3)
        for doc in docs:
            first = self.detector.detect(doc["text"])
            second = self.detector.detect(doc["text"])
            self.assertEqual(
                [(d.type, d.start, d.end) for d in first],
                [(d.type, d.start, d.end) for d in second])
            for det in first:
                self.assertEqual(doc["text"][det.start:det.end], det.text)
                self.assertLess(det.start, det.end)
            spans = detections_to_masked_spans(first)
            for start, end in spans:
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(end, len(doc["text"]))


class TabOfficialEvaluationTest(unittest.TestCase):
    def _write_gold(self, with_extra_annotation=True):
        text = "Mr John Smith lives in Warsaw."
        name_start = text.index("Mr John Smith")
        name_end = name_start + len("Mr John Smith")
        loc_start = text.index("Warsaw")
        loc_end = loc_start + len("Warsaw")
        mentions = [
            {"entity_type": "PERSON", "entity_mention_id": "m1",
             "start_offset": name_start, "end_offset": name_end,
             "span_text": "Mr John Smith", "edit_type": "check",
             "identifier_type": "DIRECT", "entity_id": "e1",
             "confidential_status": "NOT_CONFIDENTIAL"},
            {"entity_type": "LOC", "entity_mention_id": "m2",
             "start_offset": loc_start, "end_offset": loc_end,
             "span_text": "Warsaw", "edit_type": "check",
             "identifier_type": "QUASI", "entity_id": "e2",
             "confidential_status": "NOT_CONFIDENTIAL"},
            {"entity_type": "LOC", "entity_mention_id": "m3",
             "start_offset": text.index("lives"),
             "end_offset": text.index("lives") + len("lives"),
             "span_text": "lives", "edit_type": "check",
             "identifier_type": "NO_MASK", "entity_id": "e3",
             "confidential_status": "NOT_CONFIDENTIAL"},
        ]
        doc = {
            "doc_id": "synthetic-1", "text": text, "dataset_type": "dev",
            "task": ("Task: Annotate the document to anonymise the "
                     "following person: John Smith"),
            "meta": {"applicant": "John Smith", "year": 2000},
            "quality_checked": ["annotator1"],
            "annotations": {"annotator1": {"entity_mentions": mentions}},
        }
        if with_extra_annotation:
            doc["annotations"]["annotator2"] = {
                "entity_mentions": [
                    {"entity_type": "PERSON", "entity_mention_id": "m21",
                     "start_offset": name_start, "end_offset": name_end,
                     "span_text": "Mr John Smith", "edit_type": "check",
                     "identifier_type": "DIRECT", "entity_id": "e21",
                     "confidential_status": "NOT_CONFIDENTIAL"},
                    {"entity_type": "LOC", "entity_mention_id": "m22",
                     "start_offset": loc_start, "end_offset": loc_end,
                     "span_text": "Warsaw", "edit_type": "check",
                     "identifier_type": "QUASI", "entity_id": "e22",
                     "confidential_status": "NOT_CONFIDENTIAL"},
                ]}
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8")
        try:
            json.dump([doc], handle, ensure_ascii=False)
        finally:
            handle.close()
        return handle.name, name_start, name_end, loc_start, loc_end

    @unittest.skipUnless(os.path.exists(
        os.path.join(REPO_DIR, "evaluation.py")), "官方 evaluation.py 不存在")
    def test_official_evaluator_perfect_and_partial(self):
        path, ns, ne, ls, le = self._write_gold()
        try:
            with TabOfficialEvaluator(path) as evaluator:
                perfect = evaluator.evaluate(
                    {"synthetic-1": [(ns, ne), (ls, le)]})
                measures = perfect["measures"]
                self.assertAlmostEqual(measures["recall_direct_entities"], 1.0)
                self.assertAlmostEqual(measures["recall_quasi_entities"], 1.0)
                self.assertAlmostEqual(measures["token_recall"], 1.0)
                self.assertAlmostEqual(measures["token_precision"], 1.0)
                self.assertAlmostEqual(measures["token_f1"], 1.0)
                self.assertEqual(perfect["n_documents"], 1)
                self.assertTrue(perfect["backend"]["module_path"].endswith(
                    "evaluation.py"))
                partial = evaluator.evaluate({"synthetic-1": [(ns, ne)]})
                partial_measures = partial["measures"]
                self.assertAlmostEqual(
                    partial_measures["recall_direct_entities"], 1.0)
                self.assertAlmostEqual(
                    partial_measures["recall_quasi_entities"], 0.0)
                self.assertLess(partial_measures["mention_recall"], 1.0)
                with self.assertRaises(ValueError):
                    evaluator.evaluate({"synthetic-1": [(0, 9999)]})
                with self.assertRaises(ValueError):
                    evaluator.evaluate({"missing-doc": [(0, 1)]})
        finally:
            os.unlink(path)

    def test_module_imports_with_shims(self):
        module, backend = load_official_evaluation_module(REPO_DIR)
        self.assertTrue(hasattr(module, "GoldCorpus"))
        self.assertTrue(hasattr(module, "MaskedDocument"))
        self.assertTrue(hasattr(module, "evaluate"))
        self.assertEqual(os.path.abspath(backend["module_path"]),
                         os.path.abspath(
                             os.path.join(REPO_DIR, "evaluation.py")))
        self.assertIn("uses_real_spacy", backend)


if __name__ == "__main__":
    unittest.main()
