"""Regression tests for the minimal stale-termination safety fix.

No external API, no LLM calls. These tests verify:
  - stale direct entity -> controlled_failure + quarantine + explicit stop reason;
  - stale quasi-only entity cannot end all_resolved;
  - normal documents still end ok/all_resolved;
  - real edit/relocation path inducing stale direct is caught;
  - action/round trace and current output are preserved.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amo_deid.config import PolicyConfig, Tier
from amo_deid.detector import Detection
from amo_deid.pipeline import DeidEngine
from amo_deid.policy import BasePolicy, PolicyPlan, build_policy
from amo_deid.auditor import RuleAuditor
from amo_deid.schema import ActionType


class MarkStalePolicy(BasePolicy):
    name = "mark_stale_test"

    def __init__(self, stale_type=None):
        self.stale_type = stale_type

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        for entity in state.entities:
            if self.stale_type is None or entity.type == self.stale_type:
                entity.stale = True
        return PolicyPlan()


class EditLargerOnlyPolicy(BasePolicy):
    """Edits only the longest entity, leaving nested smaller entity unedited;
    relocation of the smaller entity then fails/stales via partial overlap."""
    name = "edit_larger_only"

    def plan(self, state, tier, round_index, config, budget,
             pseudonym_map, date_shift_days=0):
        if round_index > 0:
            return PolicyPlan(stop_reason="single_pass_done")
        entities = [e for e in state.entities if not e.stale and not e.handled]
        if not entities:
            return PolicyPlan()
        target = max(entities, key=lambda e: (e.end - e.start))
        from amo_deid.guardrail import build_request
        request = build_request(
            doc_state=state, entity=target,
            action=ActionType.TYPED_MASK.value, params={}, config=config,
            pseudonym_map=pseudonym_map, date_shift_days=date_shift_days,
            reason="test_edit_larger", source=self.name)
        return PolicyPlan(requests=[request])


def test_stale_direct_controlled_failure_and_quarantine():
    text = "Patient Anna was seen."
    det = Detection(type="NAME", text="Anna", start=8, end=12)
    config = PolicyConfig()
    result = DeidEngine(config).run_document(
        doc_id="stale_direct", text=text, detections=[det],
        policy=MarkStalePolicy(), tier=Tier.L2,
        policy_name="mark_stale_test", seed=7, config=config)
    assert result.status == "controlled_failure"
    assert result.status != "ok"
    assert result.metrics["stop_reason"] == "stale_direct_unresolved"
    assert result.metrics["stop_reason"] != "all_resolved"
    assert result.metrics["quarantine"] is True
    assert result.metrics["quarantine_reason"] == "stale_direct_unresolved"
    assert result.metrics["stale_unresolved_n"] == 1
    assert result.metrics["stale_unresolved_direct_n"] == 1
    assert result.error == "stale_direct_unresolved"
    assert result.text_out == text
    assert result.rounds and result.rounds[-1].stop_reason == (
        "stale_direct_unresolved")
    assert any(e.startswith("stale_unresolved:")
               for e in result.rounds[-1].errors)


def test_stale_quasi_only_blocks_all_resolved():
    text = "Patient is 34 years old."
    start = text.index("34")
    det = Detection(type="AGE", text="34", start=start, end=start + 2)
    config = PolicyConfig()
    result = DeidEngine(config).run_document(
        doc_id="stale_quasi", text=text, detections=[det],
        policy=MarkStalePolicy(stale_type="AGE"), tier=Tier.L2,
        policy_name="mark_stale_test", seed=7, config=config)
    assert result.status == "controlled_failure"
    assert result.metrics["stop_reason"] == "stale_entity_unresolved"
    assert result.metrics["stop_reason"] != "all_resolved"
    assert result.metrics["quarantine"] is True
    assert result.metrics["stale_unresolved_n"] == 1
    assert result.metrics["stale_unresolved_direct_n"] == 0
    assert result.text_out == text


def test_normal_path_still_ok_all_resolved():
    text = "Patient Anna was seen."
    det = Detection(type="NAME", text="Anna", start=8, end=12)
    config = PolicyConfig()
    result = DeidEngine(config).run_document(
        doc_id="normal", text=text, detections=[det],
        policy=build_policy("fixed_typed_mask", auditor=RuleAuditor()),
        tier=Tier.L2, policy_name="fixed_typed_mask", seed=7,
        config=config)
    assert result.status == "ok"
    assert result.metrics["stop_reason"] == "all_resolved"
    assert result.metrics["quarantine"] is False
    assert result.metrics["stale_unresolved_n"] == 0


def test_relocation_induced_stale_direct_caught_after_edit():
    # "Anna Smith" edit overlaps nested smaller "Anna" entity -> smaller entity
    # becomes stale during relocation; pipeline must not report all_resolved.
    text = "Patient Anna Smith was seen."
    detections = [
        Detection(type="NAME", text="Anna", start=8, end=12),
        Detection(type="NAME", text="Anna Smith", start=8, end=18),
    ]
    config = PolicyConfig()
    result = DeidEngine(config).run_document(
        doc_id="nested_stale", text=text, detections=detections,
        policy=EditLargerOnlyPolicy(), tier=Tier.L2,
        policy_name="edit_larger_only", seed=7, config=config)
    assert result.status == "controlled_failure"
    assert result.metrics["stop_reason"] == "stale_direct_unresolved"
    assert result.metrics["quarantine"] is True
    assert result.metrics["stale_unresolved_direct_n"] >= 1
    # current edited output is preserved (not rolled back) and trace exists
    assert "[NAME]" in result.text_out
    assert result.rounds
    assert result.action_log and result.action_log[0].action == (
        ActionType.TYPED_MASK.value)
    assert result.rounds[-1].stop_reason == "stale_direct_unresolved"
    assert any(e.startswith("stale_unresolved:")
               for e in result.rounds[-1].errors)


def _run_all():
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception:
            failed += 1
            print("FAIL", name)
            traceback.print_exc()
    print("TOTAL", len(tests), "FAILED", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
