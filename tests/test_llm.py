"""LLM 客户端与 LLM 审计器测试（使用伪传输，不发起真实网络请求）。"""

from __future__ import annotations

import io
import json
import os
import urllib.error
import unittest
from unittest import mock

from amo_deid.auditor import AuditError, LLMAuditor
from amo_deid.config import PolicyConfig
from amo_deid.detector import build_state
from amo_deid.llm_client import BudgetExceeded, ChatClient, LLMError
from amo_deid.schema import Tier


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def response_with(content: str, prompt_tokens: int = 800,
                  completion_tokens: int = 120):
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens},
    }


PAYLOAD = {
    "audit_id": "a1",
    "confidence": 0.9,
    "issues": [],
    "suggestions": [{"entity_id": "d_e000", "entity_type": "NAME",
                     "action": "pseudonymize", "params": {},
                     "rationale": "direct identifier", "confidence": 0.8}],
}


class ClientTest(unittest.TestCase):
    def setUp(self):
        os.environ["AMO_DEID_TEST_KEY"] = "sk-test-secret"
        self.client = ChatClient(
            api_key_env="AMO_DEID_TEST_KEY", max_calls=5, max_cost_cny=1.0,
            price_in=1.0, price_out=4.0)

    def tearDown(self):
        os.environ.pop("AMO_DEID_TEST_KEY", None)

    def test_missing_key_raises(self):
        client = ChatClient(api_key_env="AMO_DEID_ABSENT_KEY")
        with self.assertRaises(LLMError):
            client.chat_json([{"role": "user", "content": "hi"}])

    def test_successful_call_accounts_usage(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with(json.dumps(PAYLOAD)))):
            result = self.client.chat_json([{"role": "user", "content": "x"}])
        self.assertEqual(result["audit_id"], "a1")
        self.assertEqual(self.client.usage.calls, 1)
        self.assertEqual(self.client.usage.prompt_tokens, 800)
        self.assertAlmostEqual(self.client.usage.cost_cny,
                               800 / 1e6 * 1.0 + 120 / 1e6 * 4.0)

    def test_code_fence_stripped(self):
        fenced = "```json\n{}\n```".format(json.dumps(PAYLOAD))
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(response_with(fenced))):
            result = self.client.chat_json([{"role": "user", "content": "x"}])
        self.assertEqual(result["audit_id"], "a1")

    def test_non_json_content_raises(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with("not json at all"))):
            with self.assertRaises(LLMError):
                self.client.chat_json([{"role": "user", "content": "x"}])

    def test_call_cap_enforced(self):
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY", max_calls=1,
                            max_cost_cny=10.0)
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with(json.dumps(PAYLOAD)))):
            client.chat_json([{"role": "user", "content": "x"}])
            with self.assertRaises(BudgetExceeded):
                client.chat_json([{"role": "user", "content": "x"}])

    def test_cost_cap_enforced(self):
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY", max_calls=10,
                            max_cost_cny=0.0001, price_in=1000.0,
                            price_out=1000.0)
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with(json.dumps(PAYLOAD)))):
            with self.assertRaises(BudgetExceeded):
                client.chat_json([{"role": "user", "content": "x"}])

    def test_http_error_becomes_llm_error(self):
        error = urllib.error.HTTPError(
            "https://api.example/v1/chat/completions", 401, "Unauthorized",
            {}, io.BytesIO(b'{"error":"invalid key"}'))
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(LLMError):
                self.client.chat_json([{"role": "user", "content": "x"}])

    def test_key_not_exposed_in_usage(self):
        serialized = json.dumps(self.client.usage.as_dict())
        self.assertNotIn("sk-test-secret", serialized)


class VersionMetadataTest(unittest.TestCase):
    def test_auditor_and_prompt_versions_are_distinct(self):
        from amo_deid.auditor import resolve_versions
        from amo_deid.schema import AUDITOR_VERSION, PROMPT_VERSION
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY")
        auditor = LLMAuditor(client)
        meta = resolve_versions(auditor)
        self.assertEqual(meta["auditor_version"], AUDITOR_VERSION)
        self.assertEqual(meta["prompt_version"], PROMPT_VERSION)
        self.assertNotEqual(meta["auditor_version"], meta["prompt_version"])

    def test_legacy_prompt_version_in_auditor_version_is_normalized(self):
        from amo_deid.auditor import resolve_versions

        class LegacyAuditor:
            version = "audit-prompt-v1"
            prompt_version = "audit-prompt-v1"

        meta = resolve_versions(LegacyAuditor())
        self.assertEqual(meta["prompt_version"], "audit-prompt-v1")
        self.assertNotEqual(meta["auditor_version"], "audit-prompt-v1")
        self.assertTrue(meta["auditor_version"].startswith("llm-auditor"))

    def test_rule_auditor_reports_no_prompt(self):
        from amo_deid.auditor import RuleAuditor, resolve_versions
        meta = resolve_versions(RuleAuditor())
        self.assertEqual(meta["prompt_version"], "no-prompt")
        self.assertEqual(meta["auditor_version"], "rule-auditor-v0")


class LLMAuditorTest(unittest.TestCase):
    def setUp(self):
        os.environ["AMO_DEID_TEST_KEY"] = "sk-test-secret"
        self.state = build_state(
            "d", "Anna Novak was seen.", [])
        self.state.entities = [self.state.entities[i] for i in range(0)]
        from amo_deid.schema import SensitiveEntity
        self.state.entities = [SensitiveEntity(
            entity_id="d_e000", type="NAME", text="Anna Novak",
            start=0, end=10)]

    def tearDown(self):
        os.environ.pop("AMO_DEID_TEST_KEY", None)

    def test_valid_payload_parsed(self):
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY")
        auditor = LLMAuditor(client)
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with(json.dumps(PAYLOAD)))):
            result = auditor.audit(self.state, Tier.L2, 0, PolicyConfig())
        self.assertEqual(len(result.suggestions), 1)
        self.assertEqual(result.suggestions[0].action, "pseudonymize")

    def test_invalid_action_is_dropped_with_warning(self):
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY")
        auditor = LLMAuditor(client)
        bad = {"suggestions": [{"entity_id": "d_e000",
                                "action": "rewrite_everything"}]}
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with(json.dumps(bad)))):
            result = auditor.audit(self.state, Tier.L2, 0, PolicyConfig())
        self.assertEqual(result.suggestions, [])
        self.assertTrue(result.parse_warnings)

    def test_non_object_payload_raises_audit_error(self):
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY")
        auditor = LLMAuditor(client)
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(
                            response_with(json.dumps(["not", "object"])))):
            with self.assertRaises(AuditError):
                auditor.audit(self.state, Tier.L2, 0, PolicyConfig())

    def test_network_failure_raises_audit_error(self):
        client = ChatClient(api_key_env="AMO_DEID_TEST_KEY")
        auditor = LLMAuditor(client)
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("boom")):
            with self.assertRaises(AuditError):
                auditor.audit(self.state, Tier.L2, 0, PolicyConfig())


if __name__ == "__main__":
    unittest.main()
