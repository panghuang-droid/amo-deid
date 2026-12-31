"""冻结检测器测试：偏移正确性、类型化覆盖、误检控制。"""

from __future__ import annotations

import unittest

from amo_deid.detector import Detection, RuleDetector, build_state, freeze_detections
from amo_deid.schema import SensitiveEntity


class PatternTest(unittest.TestCase):
    def setUp(self):
        self.detector = RuleDetector()

    def types_of(self, text):
        return [(d.type, d.text) for d in self.detector.detect(text)]

    def test_mrn_span_includes_prefix(self):
        found = self.detector.detect("Records under MRN-8390820 were requested.")
        self.assertEqual([(d.type, d.text) for d in found],
                         [("MRN", "MRN-8390820")])

    def test_mrn_without_hyphen(self):
        found = self.detector.detect("Chart MRN 4471203 on file.")
        self.assertEqual([(d.type, d.text) for d in found],
                         [("MRN", "MRN 4471203")])

    def test_occupation_case_insensitive(self):
        found = self.detector.detect("Occupation: pastry chef.")
        self.assertEqual([(d.type, d.text) for d in found],
                         [("OCCUPATION", "pastry chef")])

    def test_occupation_phrase_trimmed(self):
        found = self.detector.detect(
            "She works as a long-haul truck driver and lives in Ashford.")
        occupations = [d.text for d in found if d.type == "OCCUPATION"]
        self.assertEqual(occupations, ["long-haul truck driver"])

    def test_age_and_location(self):
        found = self.detector.detect(
            "The patient is a 29-year-old pastry chef living in Ironbridge.")
        self.assertIn(("AGE", "29-year-old"), [(d.type, d.text) for d in found])
        self.assertIn(("GEOGRAPHIC_LOCATION", "Ironbridge"),
                      [(d.type, d.text) for d in found])

    def test_hospital_beats_city_overlap(self):
        found = self.detector.detect("Seen at Riverside General Hospital today.")
        spans = [(d.type, d.text) for d in found]
        self.assertIn(("HOSPITAL", "Riverside General Hospital"), spans)

    def test_email_phone_ssn(self):
        text = "Call (555) 201-4477, email a.novak@example.org, SSN 412-88-9021."
        found = {(d.type, d.text) for d in self.detector.detect(text)}
        self.assertIn(("PHONE", "(555) 201-4477"), found)
        self.assertIn(("EMAIL", "a.novak@example.org"), found)
        self.assertIn(("SSN", "412-88-9021"), found)

    def test_dates_multiple_formats(self):
        text = "Admitted April 12, 2023, reviewed 2023-05-01, born 3/4/1980."
        dates = [d.text for d in self.detector.detect(text) if d.type == "DATE"]
        self.assertIn("April 12, 2023", dates)
        self.assertIn("2023-05-01", dates)
        self.assertIn("3/4/1980", dates)

    def test_hard_negatives_not_flagged(self):
        text = ("Blood pressure 140/90, COVID-19 history, stage 3 changes, "
                "vitamin B12 daily, sepsis-3 criteria.")
        found = self.detector.detect(text)
        self.assertEqual(found, [])

    def test_name_does_not_swallow_following_lowercase_word(self):
        found = self.detector.detect("Reviewed with Dr. Hoffmann and the team.")
        names = [d.text for d in found if d.type == "NAME"]
        self.assertEqual(names, ["Hoffmann"])

    def test_name_strips_trailing_period(self):
        found = self.detector.detect("Sincerely, Dr. Novak. Cardiology.")
        names = [d.text for d in found if d.type == "NAME"]
        self.assertEqual(names, ["Novak"])

    def test_name_does_not_swallow_sentence_word(self):
        found = self.detector.detect("Ms. Sultana asked about discharge.")
        names = [d.text for d in found if d.type == "NAME"]
        self.assertEqual(names, ["Sultana"])

    def test_unicode_name_detected(self):
        found = self.detector.detect("Seen by Dr. Åström on the ward.")
        names = [d.text for d in found if d.type == "NAME"]
        self.assertEqual(names, ["Åström"])

    def test_apostrophe_name_detected(self):
        found = self.detector.detect("Ms. O'Brien consented to the plan.")
        names = [d.text for d in found if d.type == "NAME"]
        self.assertEqual(names, ["O'Brien"])

    def test_offsets_match_surface(self):
        text = ("Patient: Anna Novak. MRN-4471203. Seen at Methodist Hospital "
                "on April 12, 2023.")
        for detection in self.detector.detect(text):
            self.assertEqual(
                text[detection.start:detection.end], detection.text)


class StateBuildTest(unittest.TestCase):
    def test_build_state_assigns_ids_and_risk_class(self):
        text = "Anna Novak, MRN-4471203."
        detections = RuleDetector().detect(text)
        state = build_state("doc1", text, detections)
        self.assertEqual(len(state.entities), len(detections))
        ids = [entity.entity_id for entity in state.entities]
        self.assertEqual(len(ids), len(set(ids)))
        name_entity = next(e for e in state.entities if e.type == "NAME")
        self.assertEqual(name_entity.risk_class, "direct")

    def test_freeze_detections_is_deterministic(self):
        docs = [("d1", "Anna Novak called from Methodist Hospital.")]
        first = freeze_detections(docs)
        second = freeze_detections(docs)
        self.assertEqual(first, second)

    def test_detection_roundtrip(self):
        payload = Detection("NAME", "Anna Novak", 3, 13).to_dict()
        restored = Detection.from_dict(payload)
        self.assertEqual(restored.type, "NAME")
        self.assertEqual(restored.end, 13)


if __name__ == "__main__":
    unittest.main()
