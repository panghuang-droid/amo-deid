"""序贯引擎测试：预算、轮次、安全停止、偏移重定位、消融旁路。"""

from __future__ import annotations

import unittest

from amo_deid.auditor import (
    BaseAuditor,
    FailingAuditor,
    RawPayloadAuditor,
    RuleAuditor,
)
from amo_deid.config import PolicyConfig
from amo_deid.detector import RuleDetector
from amo_deid.pipeline import DeidEngine
from amo_deid.policy import build_policy
from amo_deid.schema import (
    AuditResult,
    AuditSuggestion,
    Tier,
)

TEXT = ("Patient: Anna Novak. MRN-4471203. Seen at Methodist Hospital on "
        "April 12, 2023. She is a 34-year-old and lives in Ashford.")


class OneAtATimeAuditor(BaseAuditor):
    """每轮只处理一个实体的审计器，用于验证预算与多轮重定位。"""

    source = "one_at_a_time"

    def audit(self, state, tier, round_index, config):
        pending = [entity for entity in state.exposed_entities()
                   if config.in_tier_scope(entity.type, tier)]
        if not pending:
            return AuditResult(round_index=round_index, source=self.source)
        entity = pending[0]
        return AuditResult(
            round_index=round_index,
            source=self.source,
            suggestions=[AuditSuggestion(
                entity_id=entity.entity_id,
                action=config.preferred_for(entity.type),
                entity_type=entity.type)])


def run(doc_id="doc1", text=TEXT, method="fixed_typed_mask", tier=Tier.L2,
        config=None, policy=None, enforce_guardrail=True):
    detector = RuleDetector()
    detections = detector.detect(text)
    engine = DeidEngine(config or PolicyConfig())
    policy = policy or build_policy(method, auditor=RuleAuditor())
    name = policy.name
    return engine.run_document(
        doc_id=doc_id, text=text, detections=detections, policy=policy,
        tier=tier, policy_name=name, split="dev", seed=3,
        enforce_guardrail=enforce_guardrail)


class BaselineTest(unittest.TestCase):
    def test_typed_mask_removes_direct_identifiers(self):
        result = run()
        self.assertEqual(result.status, "ok")
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertNotIn("MRN-4471203", result.text_out)
        self.assertNotIn("April 12, 2023", result.text_out)
        self.assertEqual(result.llm_calls, 0)
        self.assertEqual(result.text_out.count("[NAME]"), 1)

    def test_delete_baseline_removes_everything_in_scope(self):
        result = run(method="fixed_delete")
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertNotIn("Ashford", result.text_out)

    def test_l1_scope_keeps_quasi_identifiers(self):
        result = run(method="fixed_typed_mask", tier=Tier.L1)
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertIn("Ashford", result.text_out)
        self.assertIn("34-year-old", result.text_out)

    def test_deterministic_repeat(self):
        first = run(method="amo_deid", policy=None)
        second = run(method="amo_deid", policy=None)
        self.assertEqual(first.text_out, second.text_out)


class AmoDeidTest(unittest.TestCase):
    def test_amo_deid_removes_direct_identifiers(self):
        result = run(method="amo_deid")
        self.assertEqual(result.status, "ok", result.error)
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertNotIn("MRN-4471203", result.text_out)
        self.assertGreaterEqual(result.llm_calls, 1)
        self.assertLessEqual(result.llm_calls, 3)
        self.assertIn("Methodist Hospital", TEXT)
        self.assertNotIn("Methodist Hospital", result.text_out)

    def test_budget_exhaustion_stops_safely(self):
        config = PolicyConfig(max_rounds=6, max_llm_calls=2)
        result = run(policy=build_policy("amo_deid",
                                        auditor=OneAtATimeAuditor()),
                     config=config)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.metrics["stop_reason"], "budget_exhausted")
        self.assertEqual(result.status, "ok")

    def test_max_rounds_respected(self):
        config = PolicyConfig(max_rounds=2, max_llm_calls=6)
        result = run(policy=build_policy("amo_deid",
                                         auditor=OneAtATimeAuditor()),
                     config=config)
        self.assertLessEqual(len(result.rounds), 2)
        self.assertIn(result.metrics["stop_reason"],
                      ("max_rounds_reached", "all_resolved"))
        # 末轮安全网保证范围内实体不会以原文残留
        self.assertEqual(result.metrics["pending_after"], 0)

    def test_multi_round_span_integrity(self):
        config = PolicyConfig(max_rounds=8, max_llm_calls=8)
        result = run(policy=build_policy("amo_deid",
                                         auditor=OneAtATimeAuditor()),
                     config=config)
        self.assertEqual(result.status, "ok", result.error)
        self.assertEqual(result.metrics["pending_after"], 0)
        for round_record in result.rounds:
            for message in round_record.errors:
                self.assertNotIn("span_integrity", message)
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertNotIn("Methodist Hospital", result.text_out)
        # 多轮替换后所有实体都已处理，说明偏移重定位没有失效
        self.assertGreaterEqual(len(result.rounds), 2)

    def test_auditor_failure_keeps_original_text(self):
        result = run(policy=build_policy("amo_deid",
                                         auditor=FailingAuditor()))
        self.assertEqual(result.status, "error")
        self.assertEqual(result.metrics["stop_reason"], "audit_failed")
        self.assertEqual(result.text_out, TEXT)
        self.assertTrue(result.error)

    def test_empty_suggestions_trigger_safety_net(self):
        auditor = RawPayloadAuditor({"suggestions": []})
        result = run(policy=build_policy("amo_deid", auditor=auditor))
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertNotIn("MRN-4471203", result.text_out)
        self.assertEqual(result.metrics["unsafe_detected_direct"], 0)

    def test_safety_net_can_be_disabled(self):
        config = PolicyConfig(direct_safety_net=False, quasi_safety_net=False)
        auditor = RawPayloadAuditor({"suggestions": []})
        result = run(policy=build_policy("amo_deid", auditor=auditor),
                     config=config)
        self.assertEqual(result.text_out, TEXT)
        self.assertGreater(result.metrics["unsafe_detected_direct"], 0)

    def test_misaligned_suggestions_rejected_then_safety_net(self):
        auditor = RawPayloadAuditor({"suggestions": [
            {"entity_id": "e999", "action": "delete"}]})
        result = run(policy=build_policy("amo_deid", auditor=auditor))
        messages = [m for r in result.rounds for m in r.errors]
        self.assertTrue(any("不可用" in message or "实体表" in message
                            for message in messages))
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertEqual(result.metrics["unsafe_detected_direct"], 0)


class GuardrailAblationTest(unittest.TestCase):
    def _keep_name_payload(self, doc_id="doc1"):
        detector = RuleDetector()
        from amo_deid.detector import build_state
        state = build_state(doc_id, TEXT, detector.detect(TEXT))
        entity = next(e for e in state.entities if e.type == "NAME")
        return {"suggestions": [{"entity_id": entity.entity_id,
                                 "entity_type": "NAME", "action": "keep"}]}

    def _illegal_generalize_payload(self, doc_id="doc1"):
        detector = RuleDetector()
        from amo_deid.detector import build_state
        state = build_state(doc_id, TEXT, detector.detect(TEXT))
        entity = next(e for e in state.entities if e.type == "NAME")
        return {"suggestions": [{"entity_id": entity.entity_id,
                                 "entity_type": "NAME",
                                 "action": "generalize"}]}

    def test_keep_on_name_blocked_then_fallback_applied(self):
        auditor = RawPayloadAuditor(self._keep_name_payload())
        result = run(policy=build_policy("amo_deid", auditor=auditor))
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertEqual(result.metrics["unsafe_detected_direct"], 0)
        reasons = " ".join(a.reason for a in result.action_log)
        self.assertIn("policy:direct_keep_rejected", reasons)
        actions = [a.action for a in result.action_log]
        self.assertTrue(any(a in ("pseudonymize", "typed_mask", "delete")
                            for a in actions))

    def test_illegal_generalize_falls_back_to_legal_action(self):
        auditor = RawPayloadAuditor(self._illegal_generalize_payload())
        result = run(policy=build_policy("amo_deid", auditor=auditor))
        self.assertNotIn("Anna Novak", result.text_out)
        reasons = " ".join(a.reason for a in result.action_log)
        self.assertIn("guardrail_fallback", reasons)
        self.assertEqual(result.metrics["unsafe_detected_direct"], 0)

    def test_detection_hash_identical_across_methods(self):
        mask = run(method="fixed_typed_mask")
        amo = run(method="amo_deid")
        self.assertEqual(mask.metrics["detections_hash"],
                         amo.metrics["detections_hash"])
        self.assertEqual(mask.metrics["detections_count"],
                         amo.metrics["detections_count"])

    def test_quasi_keep_rejected_by_tier_semantics(self):
        detector = RuleDetector()
        from amo_deid.detector import build_state
        state = build_state("doc1", TEXT, detector.detect(TEXT))
        age_entity = next(e for e in state.entities if e.type == "AGE")
        auditor = RawPayloadAuditor({"suggestions": [
            {"entity_id": age_entity.entity_id, "entity_type": "AGE",
             "action": "keep"}]})
        result = run(policy=build_policy("amo_deid", auditor=auditor))
        self.assertIn("34-year-old", TEXT)
        self.assertNotIn("34-year-old", result.text_out)
        reasons = " ".join(a.reason for a in result.action_log)
        self.assertIn("in_scope_quasi_keep_rejected", reasons)

    def test_no_safety_net_variant_is_buildable(self):
        policy = build_policy("amo_deid_no_safety_net",
                              auditor=RawPayloadAuditor({"suggestions": []}))
        self.assertEqual(policy.name, "amo_deid_no_safety_net")
        self.assertTrue(policy.uses_audit)

    def test_quasi_safety_net_only_covers_quasi(self):
        config = PolicyConfig(direct_safety_net=False, quasi_safety_net=True)
        auditor = RawPayloadAuditor({"suggestions": []})
        result = run(policy=build_policy("amo_deid", auditor=auditor),
                     config=config)
        self.assertNotIn("34-year-old", result.text_out)
        self.assertIn("Anna Novak", result.text_out)

    def test_ablation_without_guardrail_leaks_name(self):
        auditor = RawPayloadAuditor(self._keep_name_payload())
        result = run(policy=build_policy("amo_deid_no_guardrail",
                                         auditor=auditor),
                     enforce_guardrail=False)
        self.assertIn("Anna Novak", result.text_out)
        self.assertEqual(result.metrics["guardrail_blocked"], 0)


TEXT_AUG = ("Ward note. Admitted to Ward 7B. Ward 7B was quiet overnight. "
            "Patient: Anna Novak. MRN-4471203. Seen on April 12, 2023.")


class AuditAugmentedTest(unittest.TestCase):
    """审计增强轨道：新增片段候选 + 误报纠正（amo-deid-config-0.2.0）。"""

    def _run(self, payload, config=None, text=TEXT_AUG, tier=Tier.L2):
        config = config or PolicyConfig(
            max_rounds=1, allow_new_spans=True, allow_fp_correction=True)
        auditor = RawPayloadAuditor(payload)
        return run(text=text, config=config,
                   policy=build_policy("amo_deid", auditor=auditor),
                   tier=tier)

    def test_valid_new_span_is_accepted_and_processed(self):
        result = self._run({"suggestions": [], "new_spans": [
            {"text": "Ward 7B", "type": "ID_NUMBER",
             "occurrence": 0, "reason": "bed identifier"},
            {"text": "Ward 7B", "type": "ID_NUMBER",
             "occurrence": 1, "reason": "repeated bed identifier"}]})
        self.assertEqual(result.metrics["new_span_accepted"], 2)
        self.assertEqual(result.metrics["new_span_proposed"], 2)
        self.assertNotIn("Ward 7B", result.text_out)
        log = [entry for r in result.rounds for entry in r.new_span_log]
        self.assertEqual([entry["status"] for entry in log],
                         ["accepted", "accepted"])
        self.assertEqual(log[0]["start"], TEXT_AUG.find("Ward 7B"))

    def test_invalid_new_spans_are_rejected_with_reasons(self):
        result = self._run({"suggestions": [], "new_spans": [
            {"text": "NotInDocument", "type": "NAME"},
            {"text": "Anna Novak", "type": "NAME", "start": 999, "end": 1010},
            {"text": "Ward 7B", "type": "CONDITION"},
            {"text": "X" * 81, "type": "NAME"},
            {"text": "Anna Novak", "type": "NAME"},
        ]})
        self.assertEqual(result.metrics["new_span_accepted"], 0)
        log = [entry for r in result.rounds for entry in r.new_span_log]
        reasons = sorted(entry["reason"].split(":")[0] for entry in log)
        self.assertIn("not_found_in_source_text", reasons)
        self.assertIn("type_not_allowed", reasons)
        self.assertIn("too_long", reasons)
        # 偏移错误不再单独拒绝：改为按原文定位后由重叠/存在性检查裁决
        self.assertIn("overlap_rejected",
                      [entry["status"] for entry in log])

    def test_repeated_mention_uses_occurrence_index(self):
        result = self._run({"suggestions": [], "new_spans": [
            {"text": "Ward 7B", "type": "ID_NUMBER", "occurrence": 1}]})
        self.assertEqual(result.metrics["new_span_accepted"], 1)
        self.assertEqual(result.text_out.count("Ward 7B"), 1)
        log = [entry for r in result.rounds for entry in r.new_span_log][0]
        self.assertEqual(log["start"], TEXT_AUG.rfind("Ward 7B"))

    def test_new_span_disabled_in_operator_selection_track(self):
        config = PolicyConfig(max_rounds=1, allow_new_spans=False)
        result = self._run({"suggestions": [], "new_spans": [
            {"text": "Ward 7B", "type": "ID_NUMBER"}]}, config=config)
        self.assertEqual(result.metrics["new_span_accepted"], 0)
        self.assertIn("Ward 7B", result.text_out)

    def test_high_risk_keep_is_still_locked(self):
        detector = RuleDetector()
        from amo_deid.detector import build_state
        from amo_deid.guardrail import Guardrail
        state = build_state("doc1", TEXT, detector.detect(TEXT))
        mrn = next(e for e in state.entities if e.type == "MRN")
        decision = Guardrail(PolicyConfig(
            allow_fp_correction=True)).check(
            state, mrn, "keep", mrn.text, Tier.L2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_id, "G2_high_risk_locked")
        result = self._run(
            {"suggestions": [{"entity_id": mrn.entity_id, "entity_type": "MRN",
                              "action": "keep",
                              "rationale": "looks like an internal code"}]},
            text=TEXT)
        self.assertNotIn("MRN-4471203", result.text_out)
        self.assertGreaterEqual(result.metrics["high_risk_locked_keep"], 1)

    def test_ambiguous_false_positive_can_be_kept(self):
        detector = RuleDetector()
        from amo_deid.detector import build_state
        state = build_state("doc1", TEXT, detector.detect(TEXT))
        name = next(e for e in state.entities if e.type == "NAME")
        result = self._run(
            {"suggestions": [{"entity_id": name.entity_id,
                              "entity_type": "NAME", "action": "keep",
                              "rationale": "clinical eponym, not a person",
                              "evidence": "followed by 'protocol'"}]},
            text=TEXT)
        self.assertIn("Anna Novak", result.text_out)
        self.assertEqual(result.metrics["fp_corrections"], 1)

    def test_new_span_validation_uses_only_source_text(self):
        # 金标准里存在但正文中不存在的片段必须被拒绝：校验不依赖金标准
        result = self._run({"suggestions": [], "new_spans": [
            {"text": "Ruth Đurić", "type": "NAME"}]})
        self.assertEqual(result.metrics["new_span_accepted"], 0)
        self.assertGreaterEqual(result.metrics["new_span_invalid_span"], 1)

    def test_no_legal_action_is_not_silently_released(self):
        config = PolicyConfig(max_rounds=1, direct_safety_net=False,
                              quasi_safety_net=False,
                              allowed_actions={"direct": ["keep"],
                                               "direct_date": ["keep"],
                                               "quasi": ["keep"],
                                               "clinical": ["keep"],
                                               "unknown": ["typed_mask"]})
        result = self._run({"suggestions": []}, config=config)
        self.assertGreaterEqual(result.metrics["not_released"], 1)
        self.assertIn("MRN-4471203", result.text_out)

    def test_offset_hint_is_advisory_exact_match_required(self):
        result = self._run({"suggestions": [], "new_spans": [
            {"text": "Ward 7B", "type": "ID_NUMBER",
             "start": 9999, "end": 10002},
            {"text": "Ward 9C", "type": "ID_NUMBER",
             "start": 9999, "end": 10002}]})
        self.assertEqual(result.metrics["new_span_accepted"], 1)
        self.assertEqual(result.metrics["new_span_invalid_span"], 1)
        log = [entry for r in result.rounds for entry in r.new_span_log]
        accepted = [e for e in log if e["status"] == "accepted"][0]
        self.assertIn("offset_hint_ignored", accepted["reason"])
        self.assertEqual(accepted["hint_start"], 9999)
        rejected = [e for e in log if e["status"] == "invalid_span"][0]
        self.assertEqual(rejected["reason"], "not_found_in_source_text")

    def test_track_switch_matrix(self):
        from tools.run_preexperiment import TRACKS
        self.assertFalse(TRACKS["operator_selection"]["allow_new_spans"])
        self.assertFalse(TRACKS["operator_selection"]["allow_fp_correction"])
        self.assertTrue(TRACKS["audit_augmented"]["allow_new_spans"])
        # 主方法不再允许直接标识符误报纠正
        self.assertFalse(TRACKS["audit_augmented"]["allow_fp_correction"])
        self.assertTrue(
            TRACKS["ablation_fp_correction"]["allow_fp_correction"])
        self.assertNotEqual(TRACKS["operator_selection"]["claim"],
                            TRACKS["audit_augmented"]["claim"])

    def test_main_method_rejects_keep_on_plain_name(self):
        detector = RuleDetector()
        from amo_deid.detector import build_state
        state = build_state("doc1", TEXT, detector.detect(TEXT))
        name = next(e for e in state.entities if e.type == "NAME")
        result = self._run(
            {"suggestions": [{"entity_id": name.entity_id,
                              "entity_type": "NAME", "action": "keep",
                              "rationale": "maybe a clinical eponym"}]},
            config=PolicyConfig(max_rounds=1, allow_new_spans=True,
                                allow_fp_correction=False),
            text=TEXT)
        self.assertNotIn("Anna Novak", result.text_out)
        self.assertEqual(result.metrics["fp_corrections"], 0)


class SharedAuditTraceTest(unittest.TestCase):
    """C/D 配对：同一文档同一轮只生成一份审计响应。"""

    class FakeClient:
        model = "fake-model"
        last_latency_ms = 1.0

        def __init__(self):
            self.calls = 0

        def chat_json(self, messages):
            self.calls += 1
            return {"suggestions": [], "new_spans": [], "issues": [],
                    "audit_id": "fake"}

    def test_second_method_reuses_identical_trace(self):
        import os
        import tempfile
        from amo_deid.auditor import AuditTraceStore, LLMAuditor
        from amo_deid.detector import build_state
        detector = RuleDetector()
        with tempfile.TemporaryDirectory() as tmp:
            store = AuditTraceStore(os.path.join(tmp, "trace.jsonl"))
            client = self.FakeClient()
            first = LLMAuditor(client, trace_store=store)
            second = LLMAuditor(client, trace_store=store)
            state_c = build_state("doc1", TEXT, detector.detect(TEXT))
            state_d = build_state("doc1", TEXT, detector.detect(TEXT))
            result_c = first.audit(state_c, Tier.L2, 0, PolicyConfig())
            result_d = second.audit(state_d, Tier.L2, 0, PolicyConfig())
            self.assertEqual(client.calls, 1)
            self.assertEqual(result_c.trace_hash, result_d.trace_hash)
            self.assertTrue(result_c.trace_hash)
            summary = store.summary()
            self.assertEqual(summary["traces_written"], 1)
            self.assertEqual(summary["traces_reused"], 1)

    def test_injected_fp_alteration_metric(self):
        from amo_deid.metrics import evaluate_document
        metrics = evaluate_document(
            "BP 140/90 and sepsis-3 noted.",
            "BP [ID_NUMBER] and sepsis-3 noted.",
            {"phi": [], "hard_negatives": [], "clinical_terms": []},
            injected_fp_surfaces=["140/90", "sepsis-3"])
        self.assertEqual(metrics["n_injected_fp"], 2.0)
        self.assertEqual(metrics["n_injected_fp_altered"], 1.0)
        self.assertAlmostEqual(metrics["injected_fp_alteration_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
