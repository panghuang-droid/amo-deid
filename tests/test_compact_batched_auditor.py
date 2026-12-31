import json
import os
import tempfile
import unittest
from unittest import mock

from amo_deid.auditor import (
    AuditError,
    AuditTraceStore,
    LLMAuditor,
    build_audit_prompt,
)
from amo_deid.config import PolicyConfig
from amo_deid.detector import build_state
from amo_deid.llm_client import ChatClient, LLMError
from amo_deid.schema import (
    AuditResult,
    AuditSuggestion,
    SensitiveEntity,
    Tier,
    parse_audit_payload,
)


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def response_with(content, finish_reason="stop", prompt_tokens=100,
                  completion_tokens=50):
    return {
        "choices": [{"message": {"content": content},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens},
    }


class CompactSchemaTest(unittest.TestCase):
    def test_compact_payload_normalized_and_validated(self):
        state = build_state("d", "Anna Novak", [])
        entity = SensitiveEntity(
            entity_id="d_e000", type="NAME", text="Anna Novak",
            start=0, end=10)
        payload = {
            "doc_id": "d", "b": 0,
            "s": [{"id": "d_e000", "a": "pseudonymize", "c": 0.9, "r": "dir"}],
            "i": [{"cat": "residual_direct", "id": "d_e000", "sev": 0.8,
                   "r": "dir"}],
            "n": [{"t": "Anna", "y": "NAME", "o": 0}],
        }
        result, errors = parse_audit_payload(
            payload, known_entities={"d_e000": entity})
        self.assertEqual(errors, [])
        self.assertEqual(result.suggestions[0].entity_id, "d_e000")
        self.assertEqual(result.suggestions[0].rationale, "dir")
        self.assertEqual(result.issues[0].category, "residual_direct")
        self.assertEqual(result.new_spans[0]["text"], "Anna")

    def test_compact_unknown_entity_is_rejected(self):
        payload = {
            "doc_id": "d", "b": 0,
            "s": [{"id": "d_e999", "a": "delete", "r": "dir"}],
        }
        result, errors = parse_audit_payload(
            payload, known_entities={"d_e000": object()})
        self.assertEqual(result.suggestions, [])
        self.assertTrue(any("不在当前文档实体表" in e for e in errors))


class TruncatedResponseTest(unittest.TestCase):
    def setUp(self):
        os.environ["AMO_DEID_TEST_KEY"] = "sk-test-secret"
        self.client = ChatClient(
            api_key_env="AMO_DEID_TEST_KEY", max_calls=10,
            max_cost_cny=10.0)

    def tearDown(self):
        os.environ.pop("AMO_DEID_TEST_KEY", None)

    def test_length_finish_reason_never_valid_even_if_json_parses(self):
        content = json.dumps({"doc_id": "d", "b": 0, "s": [], "i": [], "n": []})
        response = response_with(content, finish_reason="length")
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(response)):
            with self.assertRaises(LLMError):
                self.client.chat_json(
                    [{"role": "user", "content": "x"}], max_tokens=64)
        self.assertEqual(self.client.call_log[-1]["error_type"],
                         "output_truncated")
        self.assertFalse(self.client.call_log[-1]["json_valid"])

    def test_max_tokens_is_sent(self):
        captured = {}

        def fake_urlopen(request, timeout=0):
            captured["body"] = json.loads(
                request.data.decode("utf-8"))
            return FakeResponse(response_with(json.dumps({
                "doc_id": "d", "b": 0, "s": [], "i": [], "n": []})))

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.client.chat_json(
                [{"role": "user", "content": "x"}], max_tokens=321)
        self.assertEqual(captured["body"]["max_tokens"], 321)


class BatchedAuditorTest(unittest.TestCase):
    def _state_with_entities(self, count=35):
        state = build_state("doc", "text", [])
        state.entities = [
            SensitiveEntity(
                entity_id="doc_e{:03d}".format(i), type="NAME",
                text="surface{}".format(i), start=0, end=8)
            for i in range(count)]
        return state

    def test_prompt_covers_batch_entities_and_has_compact_keys(self):
        state = self._state_with_entities(3)
        messages = build_audit_prompt(
            state, Tier.L2, PolicyConfig(),
            batch_entities=state.entities[:2], batch_index=1,
            batch_total=2, allow_new_spans=False)
        user = messages[1]["content"]
        self.assertIn("doc_e000", user)
        self.assertIn("doc_e001", user)
        self.assertNotIn("doc_e002", user)
        self.assertIn("batch=1/2", user)
        self.assertIn("doc_id=doc", user)
        self.assertIn("new_spans allowed in this batch: no", user)

    def test_batches_all_entities_and_reuses_trace(self):
        class CompactFakeClient:
            model = "fake-compact"
            last_latency_ms = 1.0

            def __init__(self):
                self.calls = 0
                self.context = {}
                self.call_log = []

            def chat_json(self, messages, max_tokens=None):
                self.calls += 1
                user = messages[1]["content"]
                doc_id = user.split("doc_id=", 1)[1].split("\n", 1)[0]
                batch = int(user.split("batch=", 1)[1].split("/", 1)[0])
                ids = []
                for line in user.splitlines():
                    if line.startswith("- ") and " | NAME | " in line:
                        ids.append(line.split(" | ", 1)[0][2:])
                payload = {
                    "doc_id": doc_id, "b": batch,
                    "s": [{"id": eid, "a": "pseudonymize", "c": 0.9,
                           "r": "dir"} for eid in ids],
                    "i": [{"cat": "residual_direct", "id": eid, "sev": 0.8,
                           "r": "dir"} for eid in ids],
                    "n": [{"t": "surface0", "y": "NAME", "o": 0}]
                    if batch == 0 else [],
                }
                self.call_log.append({
                    "call_index": self.calls, "ok": True,
                    "error_type": "", "finish_reason": "stop"})
                return payload

        state_c = self._state_with_entities(35)
        state_d = self._state_with_entities(35)
        config = PolicyConfig(audit_batch_size=30, audit_compact_retries=1)
        client = CompactFakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            store = AuditTraceStore(os.path.join(tmp, "trace.jsonl"))
            first = LLMAuditor(client, trace_store=store)
            result_c = first.audit(state_c, Tier.L2, 0, config)
            self.assertEqual(client.calls, 2)
            self.assertEqual(result_c.batch_count, 2)
            self.assertEqual(result_c.batch_indices, [0, 1])
            self.assertEqual(len(result_c.suggestions), 35)
            self.assertEqual(len(result_c.new_spans), 1)
            self.assertEqual(store.written, 2)
            second = LLMAuditor(client, trace_store=store)
            result_d = second.audit(state_d, Tier.L2, 0, config)
            self.assertEqual(client.calls, 2)
            self.assertEqual(result_c.trace_hash, result_d.trace_hash)
            self.assertTrue(result_c.trace_hash)
            self.assertEqual(store.reused, 2)

    def test_merge_detects_conflict_duplicate_and_bad_offset(self):
        state = self._state_with_entities(2)
        r1 = AuditResult(
            round_index=0,
            suggestions=[
                AuditSuggestion(entity_id="doc_e000", action="pseudonymize"),
                AuditSuggestion(entity_id="doc_e001", action="typed_mask")],
            issues=[],
            new_spans=[{"text": "surface0", "type": "NAME",
                        "occurrence": 0, "start": 99, "end": 110}],
            source="x")
        r2 = AuditResult(
            round_index=0,
            suggestions=[
                AuditSuggestion(entity_id="doc_e000", action="delete"),
                AuditSuggestion(entity_id="doc_e001", action="typed_mask")],
            issues=[],
            new_spans=[
                {"text": "surface0", "type": "NAME", "occurrence": 0},
                {"text": "surface0", "type": "PHONE", "occurrence": 0}],
            source="x")
        merged = LLMAuditor._merge_batch_results([r1, r2], state)
        self.assertEqual([s.entity_id for s in merged.suggestions],
                         ["doc_e001"])
        self.assertEqual(len(merged.merge_conflicts), 2)
        self.assertGreaterEqual(merged.merge_duplicates, 1)
        self.assertEqual(merged.offset_adjustments, 1)
        self.assertIsNone(merged.new_spans[0]["start"])
        self.assertEqual(len(merged.new_spans), 1)

    def test_truncation_retries_once_then_succeeds(self):
        os.environ["AMO_DEID_TEST_KEY"] = "sk-test-secret"
        try:
            state = self._state_with_entities(2)
            content = json.dumps({
                "doc_id": "doc", "b": 0,
                "s": [{"id": "doc_e000", "a": "pseudonymize", "r": "dir"},
                      {"id": "doc_e001", "a": "pseudonymize", "r": "dir"}],
                "i": [], "n": []})
            responses = [
                response_with(content, finish_reason="length"),
                response_with(content, finish_reason="stop"),
            ]
            client = ChatClient(
                api_key_env="AMO_DEID_TEST_KEY", max_calls=10,
                max_cost_cny=10.0)
            auditor = LLMAuditor(client)
            config = PolicyConfig(
                audit_batch_size=30, audit_compact_retries=1)
            with mock.patch("urllib.request.urlopen",
                            side_effect=[FakeResponse(r) for r in responses]):
                result = auditor.audit(state, Tier.L2, 0, config)
            self.assertEqual(client.usage.calls, 2)
            self.assertEqual(result.retry_count, 1)
            self.assertEqual(result.truncated_responses, 1)
            self.assertEqual(len(result.suggestions), 2)
        finally:
            os.environ.pop("AMO_DEID_TEST_KEY", None)

    def test_truncation_twice_fails_safely(self):
        os.environ["AMO_DEID_TEST_KEY"] = "sk-test-secret"
        try:
            state = self._state_with_entities(2)
            content = json.dumps({"doc_id": "doc", "b": 0, "s": []})
            responses = [
                response_with(content, finish_reason="length"),
                response_with(content, finish_reason="length"),
            ]
            client = ChatClient(
                api_key_env="AMO_DEID_TEST_KEY", max_calls=10,
                max_cost_cny=10.0)
            auditor = LLMAuditor(client)
            config = PolicyConfig(
                audit_batch_size=30, audit_compact_retries=1)
            with mock.patch("urllib.request.urlopen",
                            side_effect=[FakeResponse(r) for r in responses]):
                with self.assertRaises(AuditError):
                    auditor.audit(state, Tier.L2, 0, config)
            self.assertEqual(client.usage.calls, 2)
            self.assertTrue(all(
                entry["error_type"] == "output_truncated"
                for entry in client.call_log))
        finally:
            os.environ.pop("AMO_DEID_TEST_KEY", None)


if __name__ == "__main__":
    unittest.main()
