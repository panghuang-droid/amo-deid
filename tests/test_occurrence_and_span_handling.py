"""Read-only characterization tests for occurrence, span, and stale handling.

These tests document current core behavior; they do NOT modify core code and
do not require external API/model access. Several tests intentionally record
known edge-case behavior (e.g., stale direct entities excluded from pending,
declared occurrence ignored when offsets are valid, duplicate rejection
unreachable because overlap is checked first). If core behavior is later
changed, the corresponding test should be updated deliberately.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amo_deid.config import PolicyConfig, Tier
from amo_deid.detector import Detection, build_state
from amo_deid.guardrail import validate_new_spans
from amo_deid.pipeline import DeidEngine
from amo_deid.policy import BasePolicy, PolicyPlan, pending_entities
from amo_deid.schema import SensitiveEntity
from amo_deid.spans import (
    Edit, apply_edits, locate_by_anchor, relocate_entities,
)


# ---------------------------------------------------------------------------
# occurrence handling / duplicate surfaces / default occurrence=0
# ---------------------------------------------------------------------------
def test_validate_new_spans_default_occurrence_is_first_match():
    text = "Anna met Anna and Anna."
    state = build_state("d1", text, [], PolicyConfig())
    raw = [{"text": "Anna", "type": "NAME"}]  # offsets absent, occurrence omitted
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert len(entities) == 1
    assert (entities[0].start, entities[0].end) == (0, 4)
    assert log[0]["status"] == "accepted"
    assert log[0]["occurrence"] == 0


def test_validate_new_spans_explicit_occurrence_selects_occurrence():
    text = "Anna met Anna and Anna."
    state = build_state("d2", text, [], PolicyConfig())
    raw = [{"text": "Anna", "type": "NAME", "occurrence": 1}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert (entities[0].start, entities[0].end) == (9, 13)
    assert log[0]["status"] == "accepted"


def test_validate_new_spans_occurrence_out_of_range_rejected():
    text = "Anna met Anna."
    state = build_state("d3", text, [], PolicyConfig())
    raw = [{"text": "Anna", "type": "NAME", "occurrence": 2}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert entities == []
    assert log[0]["status"] == "invalid_span"
    assert log[0]["reason"] == "occurrence_out_of_range:2>=2"


def test_valid_offsets_override_conflicting_occurrence_documented_behavior():
    """Current behavior: valid offsets are accepted without re-checking the
    declared occurrence (even if occurrence is out of range). Recorded here as
    a review finding, not changed in core."""
    text = "Anna met Anna."
    state = build_state("d4", text, [], PolicyConfig())
    # valid offsets point to the second "Anna"; declared occurrence=2 is out of
    # range (2 occurrences), but offsets are valid so candidate is accepted.
    raw = [{"text": "Anna", "type": "NAME", "start": 9, "end": 13,
            "occurrence": 2}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert len(entities) == 1
    assert (entities[0].start, entities[0].end) == (9, 13)
    assert log[0]["status"] == "accepted"


# ---------------------------------------------------------------------------
# anchor scoring, anchors and tie-breaking
# ---------------------------------------------------------------------------
def test_locate_by_anchor_tie_chooses_earliest_position():
    text = "Anna xxxx Anna"
    # occurrences at 0 and 10; expected=5 is equidistant
    assert locate_by_anchor(text, "Anna", 5) == (0, 4)


def test_locate_by_anchor_anchor_score_overrides_distance():
    # closer occurrence at 0, farther occurrence at 10 with matching left anchor
    text = "Anna left Anna"
    # expected=0: occurrence 0 distance 0, occurrence 10 distance 10;
    # left anchor "left " matches only occurrence at 10 (-40 score)
    assert locate_by_anchor(
        text, "Anna", 0, left_anchor="left ") == (10, 14)


def test_locate_by_anchor_right_anchor_and_window():
    text = "Anna right filler Anna"
    # right anchor " right" matches occurrence at 0
    assert locate_by_anchor(
        text, "Anna", 18, right_anchor=" right") == (0, 4)
    # outside 120-char window -> None
    far = "Anna" + ("x" * 200) + "Anna"
    assert locate_by_anchor(far, "Anna", 1000) is None


def test_locate_by_anchor_conflicting_anchors_tie_earliest():
    # occurrence 1 matches left anchor only, occurrence 2 matches right anchor
    # only; expected=6 gives equal distance and equal anchor bonus -> earliest
    text = "L Anna XX Anna R"
    assert locate_by_anchor(
        text, "Anna", 6, left_anchor="L ", right_anchor=" R") == (2, 6)


# ---------------------------------------------------------------------------
# cross-round offsets and stale relocation
# ---------------------------------------------------------------------------
def test_relocate_entities_cross_round_offsets():
    text = "Dr Smith met Bob at Clinic."
    ent = SensitiveEntity(
        entity_id="e1", type="NAME", text="Smith", start=3, end=8,
        risk_class="direct")
    # round 1: replace text before the entity
    old = text
    edits = [Edit(start=0, end=2, replacement="The doctor ")]
    report = apply_edits(old, edits)
    ents, warnings = relocate_entities(old, report.text, [ent], edits)
    assert warnings == []
    assert report.text[ents[0].start:ents[0].end] == "Smith"
    # round 2: edit text before entity again
    old2 = report.text
    edits2 = [Edit(start=0, end=3, replacement="A ")]
    report2 = apply_edits(old2, edits2)
    ents2, warnings2 = relocate_entities(old2, report2.text, ents, edits2)
    assert warnings2 == []
    assert report2.text[ents2[0].start:ents2[0].end] == "Smith"


def test_relocate_entities_marks_stale_on_overlap_and_missing():
    text = "Dr Smith met Bob."
    ent = SensitiveEntity(
        entity_id="e1", type="NAME", text="Smith", start=3, end=8,
        risk_class="direct")
    # partial overlap with edit (entity start strictly inside edit) -> stale
    edit = Edit(start=2, end=4, replacement="XX")
    report = apply_edits(text, [edit])
    ents, warnings = relocate_entities(text, report.text, [ent], [edit])
    assert ents[0].stale is True
    assert any("与编辑区间重叠，已标记 stale" in w for w in warnings)

    ent2 = SensitiveEntity(
        entity_id="e2", type="NAME", text="Smith", start=3, end=8,
        risk_class="direct", left_anchor="UNMATCHED", right_anchor="UNMATCHED")
    # edit removes the surface entirely -> anchor relocation fails -> stale
    edit2 = Edit(start=3, end=8, replacement="[NAME]")
    report2 = apply_edits(text, [edit2])
    ents2, warnings2 = relocate_entities(text, report2.text, [ent2], [edit2])
    assert ents2[0].stale is True
    assert any("无法在新文本中重新定位，已标记 stale" in w for w in warnings2)


def test_stale_direct_entity_blocks_all_resolved_and_quarantines():
    """Regression (round 2): a stale direct entity must not end as ok /
    all_resolved; it becomes controlled_failure + quarantine while preserving
    current output, status, stop reason and trace."""
    text = "Patient Anna was seen."
    det = Detection(type="NAME", text="Anna", start=8, end=12)
    config = PolicyConfig()

    class MarkStalePolicy(BasePolicy):
        name = "mark_stale_test"

        def plan(self, state, tier, round_index, config, budget,
                 pseudonym_map, date_shift_days=0):
            for entity in state.entities:
                entity.stale = True
            return PolicyPlan()

    engine = DeidEngine(config)
    result = engine.run_document(
        doc_id="stale_direct", text=text, detections=[det],
        policy=MarkStalePolicy(), tier=Tier.L2,
        policy_name="mark_stale_test", seed=7, config=config)
    assert result.status == "controlled_failure"
    assert result.metrics["stop_reason"] == "stale_direct_unresolved"
    assert result.metrics["quarantine"] is True
    assert result.metrics["quarantine_reason"] == "stale_direct_unresolved"
    assert result.metrics["stale_unresolved_direct_n"] == 1
    assert result.error == "stale_direct_unresolved"
    assert result.text_out == text  # current output preserved
    assert result.metrics["pending_after"] == 0
    assert result.rounds and result.rounds[-1].stop_reason == (
        "stale_direct_unresolved")
    assert any(e.startswith("stale_unresolved:")
               for e in result.rounds[-1].errors)
    assert result.rounds[-1].action_log if hasattr(
        result.rounds[-1], "action_log") else True


def test_stale_entity_not_pending_and_not_exposed():
    text = "Patient Anna was seen."
    state = build_state("d5", text, [], PolicyConfig())
    state.entities.append(SensitiveEntity(
        entity_id="e1", type="NAME", text="Anna", start=8, end=12,
        risk_class="direct", stale=True))
    assert state.exposed_entities() == []
    assert pending_entities(state, Tier.L2, PolicyConfig()) == []


# ---------------------------------------------------------------------------
# guardrail order: overlap before duplicate / scope; first reason only
# ---------------------------------------------------------------------------
def test_duplicate_rejected_unreachable_because_overlap_checked_first():
    text = "Anna met Bob."
    state = build_state("d6", text, [], PolicyConfig())
    raw = [{"text": "Anna", "type": "NAME", "start": 0, "end": 4},
           {"text": "Anna", "type": "NAME", "start": 0, "end": 4}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert len(entities) == 1
    assert [entry["status"] for entry in log] == [
        "accepted", "overlap_rejected"]
    assert log[1]["reason"] == "overlaps_existing_entity"


def test_nested_and_overlapping_candidates_rejected_as_overlap():
    text = "Anna met Bob."
    state = build_state("d7", text, [], PolicyConfig())
    # existing accepted candidate then nested candidate inside it
    raw = [{"text": "Anna", "type": "NAME", "start": 0, "end": 4},
           {"text": "nn", "type": "NAME", "start": 1, "end": 3}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert len(entities) == 1
    assert log[1]["status"] == "overlap_rejected"


def test_out_of_scope_candidate_overlapping_existing_reports_overlap_first():
    text = "Dr. Anna works as engineer."
    state = build_state("d8", text, [], PolicyConfig())
    # AGE is an allowed new-span type but out of L1 scope; first candidate
    # overlaps the second, so first-failure reason is overlap, not out_of_scope.
    second_text = text[4:26]
    raw = [{"text": "Anna", "type": "NAME", "start": 4, "end": 8},
           {"text": second_text, "type": "AGE",
            "start": 4, "end": 26}]
    entities, log = validate_new_spans(state, raw, Tier.L1, PolicyConfig())
    assert len(entities) == 1
    assert log[1]["status"] == "overlap_rejected"


def test_non_overlapping_out_of_scope_rejected_as_out_of_scope():
    text = "Patient is 34 years old."
    state = build_state("d9", text, [], PolicyConfig())
    start = text.index("34")
    end = start + len("34")
    raw = [{"text": "34", "type": "AGE", "start": start, "end": end}]
    entities, log = validate_new_spans(state, raw, Tier.L1, PolicyConfig())
    assert entities == []
    assert log[0]["status"] == "out_of_scope"


def test_apply_edits_rejects_overlapping_edits():
    text = "Anna met Bob."
    report = apply_edits(text, [
        Edit(start=0, end=4, replacement="[NAME]"),
        Edit(start=2, end=7, replacement="[X]"),
    ])
    assert report.applied == 0
    assert report.text == text
    assert report.errors


# ---------------------------------------------------------------------------
# Unicode and apostrophes
# ---------------------------------------------------------------------------
def test_unicode_and_apostrophe_validation_and_relocation():
    text = "Patient José O’Brien met Ana."
    state = build_state("d10", text, [], PolicyConfig())
    surface = "José O’Brien"
    start = text.index(surface)
    end = start + len(surface)
    raw = [{"text": surface, "type": "NAME", "start": start, "end": end}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert len(entities) == 1
    assert log[0]["status"] == "accepted"
    # edit before entity, relocate and confirm unicode offsets remain valid
    old = text
    edit = Edit(start=0, end=7, replacement="Pt ")
    report = apply_edits(old, [edit])
    ents, warnings = relocate_entities(old, report.text, entities, [edit])
    assert warnings == []
    assert report.text[ents[0].start:ents[0].end] == surface
    assert "’" in report.text


def test_unicode_occurrence_out_of_range_and_repeat_surface():
    text = "Zoë met Zoë and Zoë."
    state = build_state("d11", text, [], PolicyConfig())
    raw = [{"text": "Zoë", "type": "NAME", "occurrence": 2}]
    entities, log = validate_new_spans(state, raw, Tier.L2, PolicyConfig())
    assert len(entities) == 1
    assert (entities[0].start, entities[0].end) == (16, 19)
    raw3 = [{"text": "Zoë", "type": "NAME", "occurrence": 3}]
    entities3, log3 = validate_new_spans(state, raw3, Tier.L2, PolicyConfig())
    assert entities3 == []
    assert log3[0]["reason"].startswith("occurrence_out_of_range")


def _run_all():
    """Minimal runner used when pytest is not installed in the environment."""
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
