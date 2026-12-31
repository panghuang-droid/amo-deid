"""六类算子单元测试：正常/空输入/重复/相邻/Unicode/撇号/异常回退。"""

from __future__ import annotations

import datetime
import unittest
from unittest import mock

from amo_deid import lexicon, ops
from amo_deid.config import PolicyConfig
from amo_deid.schema import ActionType, SensitiveEntity
from amo_deid.spans import Edit, apply_edits


def make_entity(entity_type: str, text: str, entity_id: str = "e1",
                start: int = 0) -> SensitiveEntity:
    return SensitiveEntity(
        entity_id=entity_id, type=entity_type, text=text,
        start=start, end=start + len(text))


def run(action: str, entity: SensitiveEntity, doc_id: str = "doc1",
        params=None, config=None, pseudonym_map=None,
        date_shift_days: int = 0):
    payload = dict(params or {})
    payload["__action__"] = action
    ctx = ops.OpContext(
        doc_id=doc_id, text=entity.text, entity=entity, params=payload,
        config=config or PolicyConfig(),
        pseudonym_map=pseudonym_map if pseudonym_map is not None else {},
        date_shift_days=date_shift_days)
    return ops.run_operator(ctx)


class KeepDeleteTest(unittest.TestCase):
    def test_keep_returns_original(self):
        entity = make_entity("NAME", "Anna Novak")
        self.assertEqual(run(ActionType.KEEP.value, entity).replacement,
                         "Anna Novak")

    def test_delete_returns_empty(self):
        entity = make_entity("NAME", "Anna Novak")
        output = run(ActionType.DELETE.value, entity)
        self.assertEqual(output.replacement, "")
        self.assertTrue(output.ok)

    def test_delete_empty_entity(self):
        entity = make_entity("NAME", "")
        self.assertEqual(run(ActionType.DELETE.value, entity).replacement, "")


class TypedMaskTest(unittest.TestCase):
    def test_default_label_bracket_style(self):
        entity = make_entity("NAME", "Anna Novak")
        self.assertEqual(run(ActionType.TYPED_MASK.value, entity).replacement,
                         "[NAME]")

    def test_angle_style(self):
        config = PolicyConfig(mask_style="angle")
        entity = make_entity("DATE", "April 12, 2023")
        self.assertEqual(run(ActionType.TYPED_MASK.value, entity,
                             config=config).replacement, "<DATE>")

    def test_mrn_label_mapping(self):
        entity = make_entity("MRN", "MRN-4471203")
        self.assertEqual(run(ActionType.TYPED_MASK.value, entity).replacement,
                         "[MEDICAL_RECORD_NUMBER]")

    def test_invalid_custom_label_falls_back(self):
        entity = make_entity("NAME", "Anna Novak")
        output = run(ActionType.TYPED_MASK.value, entity,
                     params={"label": "not a label!"})
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[NAME]")

    def test_apostrophe_and_unicode(self):
        self.assertEqual(
            run(ActionType.TYPED_MASK.value,
                make_entity("NAME", "O'Brien")).replacement, "[NAME]")
        self.assertEqual(
            run(ActionType.TYPED_MASK.value,
                make_entity("NAME", "李雷")).replacement, "[NAME]")


class GeneralizeTest(unittest.TestCase):
    def test_date_to_year_english_format(self):
        entity = make_entity("DATE", "April 12, 2023")
        self.assertEqual(run(ActionType.GENERALIZE.value, entity).replacement,
                         "2023")

    def test_date_to_year_iso(self):
        entity = make_entity("DATE", "2023-04-12")
        self.assertEqual(run(ActionType.GENERALIZE.value, entity).replacement,
                         "2023")

    def test_date_unparsed_falls_back_to_mask(self):
        entity = make_entity("DATE", "sometime last year")
        output = run(ActionType.GENERALIZE.value, entity)
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[DATE]")

    def test_age_to_decade_avoids_substring_collision(self):
        output = run(ActionType.GENERALIZE.value,
                     make_entity("AGE", "34-year-old"))
        self.assertEqual(output.replacement, "30-39 years old")
        self.assertNotIn("34-year-old", output.replacement)

    def test_age_low_boundary(self):
        output = run(ActionType.GENERALIZE.value,
                     make_entity("AGE", "7-year-old"))
        self.assertEqual(output.replacement, "0-9 years old")

    def test_zip_prefix(self):
        output = run(ActionType.GENERALIZE.value, make_entity("ZIP", "45218"))
        self.assertEqual(output.replacement, "452**")

    def test_location_coarsened(self):
        output = run(ActionType.GENERALIZE.value,
                     make_entity("GEOGRAPHIC_LOCATION", "Ashford"))
        self.assertEqual(output.replacement, "the wider metropolitan area")

    def test_occupation_to_category(self):
        output = run(ActionType.GENERALIZE.value,
                     make_entity("OCCUPATION", "long-haul truck driver"))
        self.assertEqual(output.replacement, "a transport-sector worker")

    def test_unsupported_type_falls_back_to_mask(self):
        output = run(ActionType.GENERALIZE.value,
                     make_entity("NAME", "Anna Novak"))
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[NAME]")


class PseudonymizeTest(unittest.TestCase):
    def test_name_pseudonym_consistent_within_document(self):
        mapping = {}
        first = run(ActionType.PSEUDONYMIZE.value,
                    make_entity("NAME", "Anna Novak"), pseudonym_map=mapping)
        second = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("NAME", "Anna Novak", entity_id="e2"),
                     pseudonym_map=mapping)
        self.assertEqual(first.replacement, second.replacement)
        self.assertNotEqual(first.replacement, "Anna Novak")
        self.assertEqual(second.note, "pseudonym_reused")

    def test_distinct_names_get_distinct_pseudonyms(self):
        mapping = {}
        first = run(ActionType.PSEUDONYMIZE.value,
                    make_entity("NAME", "Anna Novak"), pseudonym_map=mapping)
        second = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("NAME", "Marcus Okafor", entity_id="e2"),
                     pseudonym_map=mapping)
        self.assertNotEqual(first.replacement, second.replacement)

    def test_mrn_format(self):
        output = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("MRN", "MRN-4471203"))
        self.assertRegex(output.replacement, r"^MRN-\d{6}$")

    def test_ssn_uses_reserved_prefix(self):
        output = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("SSN", "412-88-9021"))
        self.assertTrue(output.replacement.startswith("999-99-"))
        self.assertNotIn("412-88-9021", output.replacement)

    def test_email_and_phone_formats(self):
        email = run(ActionType.PSEUDONYMIZE.value,
                    make_entity("EMAIL", "anna.novak@example.org"))
        self.assertTrue(email.replacement.endswith("@example.org"))
        self.assertTrue(email.replacement.startswith("user"))
        phone = run(ActionType.PSEUDONYMIZE.value,
                    make_entity("PHONE", "(555) 201-4477"))
        self.assertRegex(phone.replacement, r"^555-01\d{2}$")

    def test_date_shift(self):
        output = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("DATE", "April 12, 2023"),
                     date_shift_days=-30)
        expected = datetime.date(2023, 4, 12) + datetime.timedelta(days=-30)
        self.assertEqual(output.replacement, expected.isoformat())

    def test_unparsed_date_falls_back(self):
        output = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("DATE", "unknown"))
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[DATE]")

    def test_unknown_type_falls_back_to_generic_mask(self):
        output = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("WEIRD_TYPE", "value"))
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[IDENTIFIER]")

    def test_apostrophe_name_supported(self):
        output = run(ActionType.PSEUDONYMIZE.value,
                     make_entity("NAME", "O'Brien"))
        self.assertTrue(output.ok)
        self.assertTrue(output.replacement)


class SemanticReplaceTest(unittest.TestCase):
    def test_hospital_generic_facility(self):
        output = run(ActionType.SEMANTIC_REPLACE.value,
                     make_entity("HOSPITAL", "Methodist Hospital"))
        self.assertEqual(output.replacement, "a tertiary care center")

    def test_occupation_semantic_category(self):
        output = run(ActionType.SEMANTIC_REPLACE.value,
                     make_entity("OCCUPATION", "elementary school teacher"))
        self.assertEqual(output.replacement, "an education-sector worker")

    def test_date_semantic(self):
        output = run(ActionType.SEMANTIC_REPLACE.value,
                     make_entity("DATE", "April 12, 2023"))
        self.assertEqual(output.replacement, "several months ago")

    def test_unsupported_type_falls_back(self):
        output = run(ActionType.SEMANTIC_REPLACE.value,
                     make_entity("NAME", "Anna Novak"))
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[NAME]")


class FallbackTest(unittest.TestCase):
    def test_unknown_action_falls_back_to_mask(self):
        output = run("not_an_action", make_entity("NAME", "Anna Novak"))
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[NAME]")
        self.assertIn("unknown_action", output.note)

    def test_operator_exception_falls_back_to_mask(self):
        entity = make_entity("DATE", "April 12, 2023")
        with mock.patch.object(lexicon, "parse_date_parts",
                               side_effect=RuntimeError("boom")):
            output = run(ActionType.PSEUDONYMIZE.value, entity)
        self.assertFalse(output.ok)
        self.assertEqual(output.replacement, "[DATE]")
        self.assertIn("operator_exception", output.note)


class AdjacentEntityTest(unittest.TestCase):
    def test_two_adjacent_entities_masked(self):
        text = "[X]"
        edits = [Edit(0, 1, "[NAME]", "e1"), Edit(1, 2, "[DATE]", "e2")]
        report = apply_edits("ab", edits)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.text, "[NAME][DATE]")
        self.assertNotEqual(text, report.text)


if __name__ == "__main__":
    unittest.main()
