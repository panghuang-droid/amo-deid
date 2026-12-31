"""结构化审计载荷的模式校验测试：非法建议被丢弃，合法建议保留。"""

from __future__ import annotations

import unittest

from amo_deid.schema import SensitiveEntity, parse_audit_payload


def known_entities():
    return {
        "e1": SensitiveEntity("e1", "NAME", "Anna Novak", 0, 10),
        "e2": SensitiveEntity("e2", "DATE", "April 12, 2023", 12, 26),
    }


def base_payload():
    return {
        "audit_id": "a1",
        "confidence": 0.7,
        "issues": [
            {"category": "residual_direct", "entity_id": "e1",
             "evidence": "name visible", "severity": 0.9},
        ],
        "suggestions": [
            {"entity_id": "e1", "entity_type": "NAME",
             "action": "pseudonymize", "params": {},
             "rationale": "direct identifier", "confidence": 0.8},
            {"entity_id": "e2", "entity_type": "DATE",
             "action": "generalize", "params": {},
             "rationale": "coarsen", "confidence": 0.6},
        ],
    }


class ValidPayloadTest(unittest.TestCase):
    def test_valid_payload_parsed(self):
        result, errors = parse_audit_payload(
            base_payload(), known_entities=known_entities())
        self.assertIsNotNone(result)
        self.assertEqual(errors, [])
        self.assertEqual(len(result.suggestions), 2)
        self.assertEqual(result.suggestions[0].action, "pseudonymize")
        self.assertEqual(len(result.issues), 1)

    def test_action_case_insensitive(self):
        payload = base_payload()
        payload["suggestions"][0]["action"] = "PSEUDONYMIZE"
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(errors, [])
        self.assertEqual(result.suggestions[0].action, "pseudonymize")


class InvalidPayloadTest(unittest.TestCase):
    def test_non_dict_payload_returns_none(self):
        result, errors = parse_audit_payload(["not", "a", "dict"])
        self.assertIsNone(result)
        self.assertTrue(errors)

    def test_suggestions_not_list_returns_none(self):
        result, errors = parse_audit_payload({"suggestions": "nope"})
        self.assertIsNone(result)
        self.assertTrue(errors)

    def test_unknown_action_dropped(self):
        payload = base_payload()
        payload["suggestions"][0]["action"] = "rewrite_document"
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.suggestions), 1)
        self.assertTrue(any("未知动作" in message for message in errors))

    def test_missing_entity_id_dropped(self):
        payload = base_payload()
        payload["suggestions"][0].pop("entity_id")
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.suggestions), 1)
        self.assertTrue(errors)

    def test_misaligned_entity_dropped(self):
        payload = base_payload()
        payload["suggestions"][0]["entity_id"] = "e404"
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.suggestions), 1)
        self.assertTrue(any("不在当前文档实体表中" in m for m in errors))

    def test_entity_type_mismatch_dropped(self):
        payload = base_payload()
        payload["suggestions"][0]["entity_type"] = "HOSPITAL"
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.suggestions), 1)
        self.assertTrue(any("不一致" in m for m in errors))

    def test_params_must_be_object(self):
        payload = base_payload()
        payload["suggestions"][0]["params"] = ["label"]
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.suggestions), 1)
        self.assertTrue(errors)

    def test_confidence_out_of_range_clamped(self):
        payload = base_payload()
        payload["suggestions"][0]["confidence"] = 3.5
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(result.suggestions[0].confidence, 1.0)
        self.assertTrue(errors)

    def test_duplicate_suggestion_dropped(self):
        payload = base_payload()
        payload["suggestions"].append(dict(payload["suggestions"][0]))
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.suggestions), 2)
        self.assertTrue(any("重复" in m for m in errors))

    def test_unknown_issue_category_ignored(self):
        payload = base_payload()
        payload["issues"].append({"category": "made_up_category",
                                  "entity_id": "e1"})
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertEqual(len(result.issues), 1)
        self.assertTrue(any("未知类别" in m for m in errors))

    def test_all_suggestions_invalid_yields_empty_result(self):
        payload = {"suggestions": [{"entity_id": "e1", "action": "boom"}]}
        result, errors = parse_audit_payload(
            payload, known_entities=known_entities())
        self.assertIsNotNone(result)
        self.assertEqual(result.suggestions, [])
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
