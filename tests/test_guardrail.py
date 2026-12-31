"""硬护栏单元测试：高风险标识符不得保留、违规动作被拦截并记录原因。"""

from __future__ import annotations

import unittest

from amo_deid.config import PolicyConfig
from amo_deid.guardrail import ActionRequest, Guardrail, build_request
from amo_deid.schema import ActionType, DocumentState, SensitiveEntity, Tier


def make_state(text: str, entities=None) -> DocumentState:
    return DocumentState(
        doc_id="doc1", text=text, entities=list(entities or []))


def make_entity(entity_type: str, text: str, start: int = 0,
                entity_id: str = "e1") -> SensitiveEntity:
    return SensitiveEntity(
        entity_id=entity_id, type=entity_type, text=text,
        start=start, end=start + len(text))


class HardIdentifierTest(unittest.TestCase):
    def setUp(self):
        self.config = PolicyConfig()
        self.guardrail = Guardrail(self.config)

    def test_keep_on_direct_identifier_blocked(self):
        entity = make_entity("NAME", "Anna Novak")
        decision = self.guardrail.check(
            make_state("Anna Novak", [entity]), entity,
            ActionType.KEEP.value, "Anna Novak", Tier.L2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G2_action_not_allowed")
        self.assertTrue(decision.reason)

    def test_semantic_replace_on_name_blocked(self):
        entity = make_entity("NAME", "Anna Novak")
        decision = self.guardrail.check(
            make_state("Anna Novak", [entity]), entity,
            ActionType.SEMANTIC_REPLACE.value, "the patient", Tier.L3)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G2_action_not_allowed")

    def test_generalize_on_name_blocked(self):
        entity = make_entity("NAME", "Anna Novak")
        decision = self.guardrail.check(
            make_state("Anna Novak", [entity]), entity,
            ActionType.GENERALIZE.value, "A. N.", Tier.L2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G2_action_not_allowed")

    def test_pseudonymize_on_name_allowed(self):
        entity = make_entity("NAME", "Anna Novak")
        decision = self.guardrail.check(
            make_state("Anna Novak", [entity]), entity,
            ActionType.PSEUDONYMIZE.value, "Hollis Pemberton", Tier.L2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.rule_id, "G_OK")

    def test_generalize_allowed_for_date(self):
        entity = make_entity("DATE", "April 12, 2023")
        decision = self.guardrail.check(
            make_state("April 12, 2023", [entity]), entity,
            ActionType.GENERALIZE.value, "2023", Tier.L2)
        self.assertTrue(decision.allowed)


class ScopeAndProtectionTest(unittest.TestCase):
    def setUp(self):
        self.config = PolicyConfig()
        self.guardrail = Guardrail(self.config)

    def test_l1_scope_excludes_quasi(self):
        entity = make_entity("AGE", "34-year-old")
        decision = self.guardrail.check(
            make_state("34-year-old", [entity]), entity,
            ActionType.GENERALIZE.value, "30-39-year-old", Tier.L1)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G1_tier_scope")

    def test_l2_scope_excludes_occupation(self):
        entity = make_entity("OCCUPATION", "truck driver")
        decision = self.guardrail.check(
            make_state("truck driver", [entity]), entity,
            ActionType.GENERALIZE.value, "a transport-sector worker", Tier.L2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G1_tier_scope")

    def test_l3_allows_occupation(self):
        entity = make_entity("OCCUPATION", "truck driver")
        decision = self.guardrail.check(
            make_state("truck driver", [entity]), entity,
            ActionType.GENERALIZE.value, "a transport-sector worker", Tier.L3)
        self.assertTrue(decision.allowed)

    def test_clinical_content_cannot_be_deleted(self):
        entity = make_entity("CLINICAL", "metformin")
        decision = self.guardrail.check(
            make_state("metformin", [entity]), entity,
            ActionType.DELETE.value, "", Tier.L2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G3_clinical_protected")


class ReplacementValidationTest(unittest.TestCase):
    def setUp(self):
        self.config = PolicyConfig()
        self.guardrail = Guardrail(self.config)
        self.entity = make_entity("NAME", "Novak")

    def check(self, action, replacement):
        return self.guardrail.check(
            make_state("Novak", [self.entity]), self.entity, action,
            replacement, Tier.L2)

    def test_empty_replacement_for_mask_blocked(self):
        self.assertFalse(self.check(ActionType.TYPED_MASK.value, "").allowed)

    def test_replacement_containing_source_blocked(self):
        decision = self.check(ActionType.PSEUDONYMIZE.value, "Novak Junior")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G5_replacement_leaks_source")

    def test_replacement_equal_to_source_blocked(self):
        decision = self.check(ActionType.PSEUDONYMIZE.value, "Novak")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G6_no_op_replacement")

    def test_invalid_mask_format_blocked(self):
        decision = self.check(ActionType.TYPED_MASK.value, "MASKED")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G7_invalid_mask_format")

    def test_overlong_replacement_blocked(self):
        decision = self.check(ActionType.PSEUDONYMIZE.value, "x" * 130)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G8_replacement_too_long")


class ScreenTest(unittest.TestCase):
    def setUp(self):
        self.config = PolicyConfig()
        self.guardrail = Guardrail(self.config)
        self.text = "Patient Anna Novak. Admitted April 12, 2023."
        self.entities = [
            make_entity("NAME", "Anna Novak", self.text.index("Anna Novak"),
                        "e1"),
            make_entity("DATE", "April 12, 2023",
                        self.text.index("April 12, 2023"), "e2"),
        ]
        self.state = make_state(self.text, self.entities)

    def test_unknown_entity_rejected(self):
        approved, blocked = self.guardrail.screen(
            self.state,
            [ActionRequest(entity_id="missing", action="delete")], Tier.L2)
        self.assertEqual(approved, [])
        self.assertEqual(blocked[0].rule_id, "G0_unknown_entity")

    def test_conflicting_actions_on_same_entity(self):
        requests = [
            ActionRequest(entity_id="e1", action="pseudonymize",
                          replacement="Hollis Pemberton"),
            ActionRequest(entity_id="e1", action="delete", replacement=""),
        ]
        approved, blocked = self.guardrail.screen(self.state, requests, Tier.L2)
        self.assertEqual(len(approved), 1)
        self.assertEqual(blocked[0].rule_id, "G9_conflicting_action")

    def test_residual_violations_detected_and_resolved(self):
        violations = self.guardrail.residual_violations(self.state, Tier.L2)
        self.assertEqual(len(violations), 2)
        for entity in self.entities:
            entity.handled = True
        self.assertEqual(
            self.guardrail.residual_violations(self.state, Tier.L2), [])

    def test_build_request_produces_auditable_replacement(self):
        request = build_request(
            self.state, self.entities[0], ActionType.PSEUDONYMIZE.value,
            config=self.config, pseudonym_map={}, reason="test")
        self.assertNotEqual(request.replacement, "Anna Novak")
        decision = self.guardrail.check(
            self.state, self.entities[0], request.action,
            request.replacement, Tier.L2)
        self.assertTrue(decision.allowed)


if __name__ == "__main__":
    unittest.main()
