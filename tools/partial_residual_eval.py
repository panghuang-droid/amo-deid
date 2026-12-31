"""Fix document-set aggregation for partial-residual analysis.

Occurrence-level definitions are unchanged:
  full    = preserved_len == len(occurrence)
  partial = 0 < preserved_len < len(occurrence)
Document sets are built explicitly:
  full, partial, any=full|partial, states=full-only/partial-only/both/neither.
Outputs go to analysis/partial_residual_eval/ when run. Offline only: frozen
detections + cached audit traces, no API/LLM calls. No text is emitted.
The public copy omits generation of pending manual-review label CSVs.
"""
from __future__ import annotations

import collections
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "partial_residual_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amo_deid.asq_loader import load_asq
from amo_deid.auditor import AuditTraceStore, LLMAuditor
from amo_deid.config import PolicyConfig, Tier
from amo_deid.metrics import DIRECT_GOLD_TYPES, MIN_SURFACE_LENGTH
from amo_deid.pipeline import DeidEngine, _OriginalSpanTracker
from amo_deid.policy import build_policy
from amo_deid import Detection
from amo_deid import pipeline as pipeline_mod
from tools.run_preexperiment import METHOD_CONFIG_OVERRIDES

RUN_TEST = ROOT / "runs/20261230T185606_test100_realner_frozen_api"
RUN_ASQ = ROOT / "runs/20261230T164015_asq1051_v1_api"
METHODS = ["raw", "fixed_typed_mask", "single_op_pseudonymize",
           "multi_op_no_audit", "amo_deid_no_safety_net", "amo_deid"]
STATES = ("full-only", "partial-only", "both", "neither")


class NoApiClient:
    model = "offline-trace-only"
    context = {}

    def __init__(self):
        self.attempted_network_calls = 0
        self.last_latency_ms = 0.0
        self.call_log = []
        self.context = {}

    def chat_json(self, messages, temperature=0.0, max_tokens=None):
        self.attempted_network_calls += 1
        raise RuntimeError("offline replay refused network call")


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def usable(surface):
    return len(surface.strip()) >= MIN_SURFACE_LENGTH


def contains_word_bounded(haystack, needle):
    if not needle:
        return False
    h, n = haystack.lower(), needle.lower()
    start = 0
    while True:
        idx = h.find(n, start)
        if idx < 0:
            return False
        before = h[idx - 1] if idx > 0 else ""
        after = h[idx + len(n)] if idx + len(n) < len(h) else ""
        if not (before and before.isalnum()) and not (after and after.isalnum()):
            return True
        start = idx + 1


def build_trace_store(path):
    store = AuditTraceStore(path="")
    for row in load_jsonl(path):
        r = int(row["round_index"])
        for bi in (0, None):
            store._cache[store._key(row["doc_id"], r, bi)] = row
    return store


_TRACKER = {"tracker": None}
_orig_apply = pipeline_mod.apply_edits


def _w_apply(old_text, edits):
    report = _orig_apply(old_text, edits)
    if _TRACKER["tracker"] is not None:
        _TRACKER["tracker"].update(old_text, edits)
    return report


pipeline_mod.apply_edits = _w_apply


def make_config(method):
    cfg = copy.deepcopy(PolicyConfig())
    cfg.validate()
    for key, value in METHOD_CONFIG_OVERRIDES.get(method, {}).items():
        setattr(cfg, key, value)
    if method in ("amo_deid", "amo_deid_no_safety_net"):
        cfg.allow_new_spans = True
        cfg.allow_fp_correction = False
    else:
        cfg.allow_new_spans = False
        cfg.allow_fp_correction = False
    return cfg


# ---------------------------------------------------------------------------
# Pure document-set aggregation + invariants (tested separately)
# ---------------------------------------------------------------------------
def aggregate_document_sets(all_docs, full_docs, partial_docs):
    """Return disjoint state sets and verify all required identities."""
    all_docs = set(all_docs)
    full = set(full_docs)
    partial = set(partial_docs)
    if not full <= all_docs:
        raise ValueError("full set contains unknown docs")
    if not partial <= all_docs:
        raise ValueError("partial set contains unknown docs")
    full_only = full - partial
    partial_only = partial - full
    both = full & partial
    any_set = full | partial
    neither = all_docs - any_set
    # disjointness and exhaustiveness
    parts = [full_only, partial_only, both, neither]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if parts[i] & parts[j]:
                raise AssertionError("states not disjoint")
    if set().union(*parts) != all_docs:
        raise AssertionError("states do not cover all documents")
    # required identities
    if len(full_only) + len(partial_only) + len(both) + len(neither) != len(all_docs):
        raise AssertionError("state counts do not sum to N")
    if any_set != (full_only | partial_only | both):
        raise AssertionError("any != full_only|partial_only|both")
    if full != (full_only | both):
        raise AssertionError("full != full_only|both")
    if partial != (partial_only | both):
        raise AssertionError("partial != partial_only|both")
    return {
        "full_set": sorted(full),
        "partial_set": sorted(partial),
        "any_set": sorted(any_set),
        "full_only_set": sorted(full_only),
        "partial_only_set": sorted(partial_only),
        "both_set": sorted(both),
        "neither_set": sorted(neither),
        "counts": {
            "all_documents": len(all_docs),
            "full": len(full),
            "partial": len(partial),
            "any": len(any_set),
            "full-only": len(full_only),
            "partial-only": len(partial_only),
            "both": len(both),
            "neither": len(neither),
        },
        "identities": {
            "states_disjoint_and_exhaustive": True,
            "state_sum_equals_N": (
                len(full_only) + len(partial_only) + len(both)
                + len(neither) == len(all_docs)),
            "any_equals_full_only_plus_partial_only_plus_both":
                any_set == (full_only | partial_only | both),
            "full_equals_full_only_plus_both":
                full == (full_only | both),
            "partial_equals_partial_only_plus_both":
                partial == (partial_only | both),
        },
    }


def old_buggy_partial_any_count(full_docs, partial_docs):
    """Reproduce round-1 erroneous aggregation: doc flag set on any partial
    occurrence and any=flag only in that branch; returns |P| as old partial-only
    / any count (even if a doc is also in full)."""
    return len(set(partial_docs))


# ---------------------------------------------------------------------------
# Occurrence analysis (unchanged definitions)
# ---------------------------------------------------------------------------
def validate_tracker_segments(doc, text_out, segments):
    errors = []
    cursor = 0
    for cs, ce, os_, oe in segments:
        if cs != cursor:
            errors.append("gap_or_overlap")
        if cs > ce or (os_ is not None and os_ > oe):
            errors.append("invalid_bounds")
        if os_ is None:
            if ce > len(text_out):
                errors.append("out_of_output_bounds")
        else:
            if ce - cs != oe - os_:
                errors.append("length_mismatch")
            if text_out[cs:ce] != doc["text"][os_:oe]:
                errors.append("text_mismatch")
        cursor = ce
    if cursor != len(text_out):
        errors.append("coverage_mismatch")
    return errors


def preserved_ranges(segments, s, e):
    ranges = []
    for cs, ce, os_, oe in segments:
        if os_ is None:
            continue
        a, b = max(s, os_), min(e, oe)
        if a < b:
            ranges.append((a, b))
    ranges.sort()
    merged = []
    for a, b in ranges:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def analyze_doc(doc, text_out, segments):
    occurrences = []
    gold_direct = [
        g for g in doc.get("phi", [])
        if g.get("type") in DIRECT_GOLD_TYPES and usable(g["text"])]
    for idx, g in enumerate(gold_direct):
        s, e = g["start"], g["end"]
        ranges = preserved_ranges(segments, s, e)
        preserved_len = sum(b - a for a, b in ranges)
        full = preserved_len == (e - s)
        partial = 0 < preserved_len < (e - s)
        alnum_len = sum(1 for a, b in ranges
                        for ch in doc["text"][a:b] if ch.isalnum())
        n_runs = len(ranges)
        touches_start = any(a == s for a, b in ranges)
        touches_end = any(b == e for a, b in ranges)
        boundary_only = (
            (n_runs == 1 and (touches_start or touches_end))
            or all(a == s or b == e for a, b in ranges))
        surface = g["text"]
        proxy = surface.lower() in text_out.lower()
        wb = contains_word_bounded(text_out, surface)
        occurrences.append({
            "occurrence_index": idx,
            "type": g["type"],
            "start": s, "end": e, "len": e - s,
            "preserved_len": preserved_len,
            "alnum_len": alnum_len,
            "runs": n_runs,
            "boundary_only": boundary_only,
            "full": full,
            "partial": partial,
            "any": preserved_len > 0,
            "proxy_surface_anywhere": proxy,
            "proxy_but_not_full_aligned": proxy and not full,
            "proxy_but_not_preserved": proxy and preserved_len == 0,
            "word_bounded_surface": wb,
            "single_char_partial": partial and preserved_len == 1,
            "punct_only_partial": partial and alnum_len == 0,
            "low_substance_partial": partial and alnum_len < 3,
            "substantive_partial": partial and alnum_len >= 3,
        })
    near = collections.Counter()
    for o in occurrences:
        if o["full"]:
            near["full_occ"] += 1
        if o["partial"]:
            near["partial_occ"] += 1
        if o["full"] or o["partial"]:
            near["any_occ"] += 1
        if o["proxy_but_not_full_aligned"]:
            near["proxy_not_full_occ"] += 1
        if o["proxy_but_not_preserved"]:
            near["proxy_not_preserved_occ"] += 1
        if o["single_char_partial"]:
            near["single_char_partial_occ"] += 1
        if o["punct_only_partial"]:
            near["punct_only_partial_occ"] += 1
        if o["low_substance_partial"]:
            near["low_substance_partial_occ"] += 1
        if o["substantive_partial"]:
            near["substantive_partial_occ"] += 1
    return {
        "occurrences": occurrences,
        "near": near,
        "has_full": near["full_occ"] > 0,
        "has_partial": near["partial_occ"] > 0,
        "has_any": near["any_occ"] > 0,
    }


def doc_occurrence_identity_check(near):
    return (near.get("any_occ", 0)
            == near.get("full_occ", 0) + near.get("partial_occ", 0))


def new_method_agg():
    return {
        "doc_rows": [],
        "occurrence_cases": [],
        "occs": collections.Counter(),
        "doc_counts": collections.Counter(),
        "over_trigger": collections.Counter(),
        "tracker_errors": 0,
        "replay_text_mismatches": 0,
        "proxy_mismatches": 0,
        "network_calls": 0,
        "identity_failures": 0,
    }


def add_doc_result(agg, ds_name, method, doc_id, res, validation_errors):
    if validation_errors:
        agg["tracker_errors"] += len(validation_errors)
    if not doc_occurrence_identity_check(res["near"]):
        agg["identity_failures"] += 1
    for k, v in res["near"].items():
        agg["occs"][k] += v
    near = res["near"]
    if near.get("full_occ", 0):
        agg["doc_counts"]["full_docs"] += 1
    if near.get("partial_occ", 0):
        agg["doc_counts"]["partial_docs"] += 1
    if near.get("any_occ", 0):
        agg["doc_counts"]["any_docs"] += 1
    if near.get("proxy_not_full_occ", 0):
        agg["doc_counts"]["proxy_not_full_docs"] += 1
    if near.get("single_char_partial_occ", 0):
        agg["doc_counts"]["single_char_partial_docs"] += 1
    if near.get("punct_only_partial_occ", 0):
        agg["doc_counts"]["punct_only_partial_docs"] += 1
    if near.get("low_substance_partial_occ", 0):
        agg["doc_counts"]["low_substance_partial_docs"] += 1
    if near.get("substantive_partial_occ", 0):
        agg["doc_counts"]["substantive_partial_docs"] += 1
    agg["doc_rows"].append({
        "dataset": ds_name, "method": method, "doc_id": doc_id,
        "full_occ": near.get("full_occ", 0),
        "partial_occ": near.get("partial_occ", 0),
        "any_occ": near.get("any_occ", 0),
        "proxy_but_not_full_aligned_occ":
            near.get("proxy_not_full_occ", 0),
        "proxy_but_not_preserved_occ":
            near.get("proxy_not_preserved_occ", 0),
        "single_char_partial_occ":
            near.get("single_char_partial_occ", 0),
        "punct_only_partial_occ": near.get("punct_only_partial_occ", 0),
        "low_substance_partial_occ":
            near.get("low_substance_partial_occ", 0),
        "substantive_partial_occ":
            near.get("substantive_partial_occ", 0),
        "full_flag": int(near.get("full_occ", 0) > 0),
        "partial_flag": int(near.get("partial_occ", 0) > 0),
    })
    for o in res["occurrences"]:
        if not (o["partial"] or o["proxy_but_not_full_aligned"]):
            continue
        agg["occurrence_cases"].append({
            "dataset": ds_name, "method": method, "doc_id": doc_id,
            "occurrence_index": o["occurrence_index"],
            "gold_type": o["type"],
            "orig_start": o["start"], "orig_end": o["end"],
            "occurrence_len": o["len"],
            "preserved_len": o["preserved_len"],
            "alnum_len": o["alnum_len"],
            "runs": o["runs"],
            "boundary_only": o["boundary_only"],
            "full": int(o["full"]), "partial": int(o["partial"]),
            "single_char_partial": int(o["single_char_partial"]),
            "punct_only_partial": int(o["punct_only_partial"]),
            "low_substance_partial": int(o["low_substance_partial"]),
            "substantive_partial": int(o["substantive_partial"]),
            "proxy_surface_anywhere": int(o["proxy_surface_anywhere"]),
            "proxy_but_not_full_aligned":
                int(o["proxy_but_not_full_aligned"]),
            "proxy_but_not_preserved": int(o["proxy_but_not_preserved"]),
        })
    agg["_pending_flags"] = (
        bool(near.get("full_occ", 0)), bool(near.get("partial_occ", 0)))


def finalize_method(agg, ds_name, method):
    rows = agg["doc_rows"]
    all_docs = [r["doc_id"] for r in rows]
    full_docs = [r["doc_id"] for r in rows if r["full_flag"]]
    partial_docs = [r["doc_id"] for r in rows if r["partial_flag"]]
    states = aggregate_document_sets(all_docs, full_docs, partial_docs)
    # attach state to doc rows
    state_map = {}
    for st, key in (("full-only", "full_only_set"),
                    ("partial-only", "partial_only_set"),
                    ("both", "both_set"),
                    ("neither", "neither_set")):
        for d in states[key]:
            state_map[d] = st
    for r in rows:
        r["state"] = state_map[r["doc_id"]]
    # occurrence totals
    occ = agg["occs"]
    if occ.get("any_occ", 0) != occ.get("full_occ", 0) + occ.get("partial_occ", 0):
        raise AssertionError(
            f"{ds_name}/{method}: occurrence any != full+partial")
    # document-level occurrence counts must agree with sets
    full_docs_from_rows = {r["doc_id"] for r in rows if r["full_occ"] > 0}
    partial_docs_from_rows = {r["doc_id"] for r in rows
                              if r["partial_occ"] > 0}
    if full_docs_from_rows != set(full_docs):
        raise AssertionError("full doc count mismatch")
    if partial_docs_from_rows != set(partial_docs):
        raise AssertionError("partial doc count mismatch")
    if agg["identity_failures"]:
        raise AssertionError("per-doc occurrence identity failures")
    summary = {
        "n_docs": len(rows),
        "document_state_counts": states["counts"],
        "document_sets": {
            "full": len(states["full_set"]),
            "partial": len(states["partial_set"]),
            "any": len(states["any_set"]),
            "state_counts": states["counts"],
        },
        "invariants": states["identities"],
        "occurrence_counts": {
            "full": occ.get("full_occ", 0),
            "partial": occ.get("partial_occ", 0),
            "any": occ.get("any_occ", 0),
            "proxy_but_not_full_aligned": occ.get("proxy_not_full_occ", 0),
            "proxy_but_not_preserved": occ.get("proxy_not_preserved_occ", 0),
            "single_char_partial": occ.get("single_char_partial_occ", 0),
            "punct_only_partial": occ.get("punct_only_partial_occ", 0),
            "low_substance_partial": occ.get("low_substance_partial_occ", 0),
            "substantive_partial": occ.get("substantive_partial_occ", 0),
        },
        "occurrence_document_counts": {
            "full": agg["doc_counts"].get("full_docs", 0),
            "partial": agg["doc_counts"].get("partial_docs", 0),
            "any": agg["doc_counts"].get("any_docs", 0),
            "proxy_but_not_full_aligned":
                agg["doc_counts"].get("proxy_not_full_docs", 0),
            "single_char_partial":
                agg["doc_counts"].get("single_char_partial_docs", 0),
            "punct_only_partial":
                agg["doc_counts"].get("punct_only_partial_docs", 0),
            "low_substance_partial":
                agg["doc_counts"].get("low_substance_partial_docs", 0),
            "substantive_partial":
                agg["doc_counts"].get("substantive_partial_docs", 0),
        },
        "verification": {
            "tracker_validation_errors": agg["tracker_errors"],
            "replay_text_mismatches": agg["replay_text_mismatches"],
            "proxy_mismatches": agg["proxy_mismatches"],
            "network_calls": agg["network_calls"],
        },
    }
    return summary, rows, states


def process_raw(docs, ds_name):
    agg = new_method_agg()
    for doc_id in sorted(docs):
        doc = docs[doc_id]
        text = doc["text"]
        tracker = _OriginalSpanTracker(len(text))
        segments = tracker.segments
        res = analyze_doc(doc, text, segments)
        errors = validate_tracker_segments(doc, text, segments)
        proxy_raw = int(any(
            g["text"].lower() in text.lower()
            for g in doc.get("phi", [])
            if g.get("type") in DIRECT_GOLD_TYPES and usable(g["text"])))
        if proxy_raw != int(res["has_full"]):
            agg["proxy_mismatches"] += 1
        add_doc_result(agg, ds_name, "raw", doc_id, res, errors)
    return agg


def run_frozen(docs, run_dir, ds_name):
    run_dir = Path(run_dir)
    records = load_jsonl(run_dir / "records.jsonl")
    frozen = {r["doc_id"]: r["detections"]
              for r in load_jsonl(run_dir / "frozen_detections.jsonl")}
    trace_store = build_trace_store(run_dir / "audit_trace.jsonl")
    base_config = PolicyConfig()
    base_config.validate()
    engine = DeidEngine(base_config)
    by_key = {(r["doc_id"], r["method"]): r for r in records}
    methods = sorted({r["method"] for r in records})
    out = {}
    for method in methods:
        client = NoApiClient()
        auditor = LLMAuditor(client, trace_store=trace_store) \
            if method in ("amo_deid", "amo_deid_no_safety_net") else None
        cfg = make_config(method)
        agg = new_method_agg()
        for doc_id in sorted(k for k in docs if (k, method) in by_key):
            rec = by_key[(doc_id, method)]
            if rec.get("status") != "ok":
                continue
            doc = docs[doc_id]
            tracker = _OriginalSpanTracker(len(doc["text"]))
            _TRACKER["tracker"] = tracker
            policy = build_policy(method, auditor=auditor)
            result = engine.run_document(
                doc_id=doc_id, text=doc["text"],
                detections=[Detection.from_dict(x)
                            for x in frozen.get(doc_id, [])],
                policy=policy, tier=Tier.L2, policy_name=method,
                split=doc.get("split", ""), seed=7,
                enforce_guardrail=True, config=cfg,
                metadata={"vp_id": doc_id,
                          "template": doc.get("template",
                                             doc.get("stratum", ""))})
            _TRACKER["tracker"] = None
            if result.text_out != rec.get("text_out"):
                agg["replay_text_mismatches"] += 1
            text_out = rec.get("text_out") or result.text_out
            segments = tracker.segments
            res = analyze_doc(doc, text_out, segments)
            errors = validate_tracker_segments(doc, text_out, segments)
            proxy_recomputed = int(any(
                o["proxy_surface_anywhere"] for o in res["occurrences"]))
            if proxy_recomputed != int(rec["metrics"]["doc_hard_leak"]):
                agg["proxy_mismatches"] += 1
            add_doc_result(agg, ds_name, method, doc_id, res, errors)
        agg["network_calls"] = client.network_calls = (
            client.attempted_network_calls)
        out[method] = agg
    return out


def main():
    pre = {d["doc_id"]: d for d in load_jsonl(
        ROOT / "data/pre/pre_corpus_v3.jsonl") if d.get("split") == "test"}
    asq = {d["doc_id"]: d for d in load_asq(str(ROOT / "asq_phi.jsonl"))}
    specs = {
        "self_built_test100": {"docs": pre, "N": 100, "run": RUN_TEST},
        "asq1051": {"docs": asq, "N": 1051, "run": RUN_ASQ},
    }
    summary = {
        "version": "review_round3_fixed_aggregation_v1",
        "definitions": {
            "occurrence_full": "preserved_len == occurrence length",
            "occurrence_partial": "0 < preserved_len < occurrence length",
            "occurrence_any": "full OR partial (occurrence-level union)",
            "full_only": "full - partial",
            "partial_only": "partial - full",
            "both": "full AND partial",
            "neither": "all_documents - (full UNION partial)",
            "any_docs": "full UNION partial",
            "proxy_but_not_full_aligned":
                "usable gold direct surface appears anywhere in output but "
                "the aligned occurrence is not full",
        },
        "datasets": {},
    }
    all_doc_rows = []
    all_occurrence_cases = []
    for ds_name, spec in specs.items():
        docs = spec["docs"]
        method_aggs = {"raw": process_raw(docs, ds_name)}
        method_aggs.update(run_frozen(docs, spec["run"], ds_name))
        ds_summary = {"N": spec["N"], "methods": {}, "identity_checks": {}}
        for method, agg in method_aggs.items():
            ms, rows, states = finalize_method(agg, ds_name, method)
            # add state to occurrence cases
            doc_state = {r["doc_id"]: r["state"] for r in rows}
            for c in agg["occurrence_cases"]:
                c["doc_state"] = doc_state[c["doc_id"]]
            all_doc_rows.extend(rows)
            all_occurrence_cases.extend(agg["occurrence_cases"])
            ds_summary["methods"][method] = ms
            ds_summary["identity_checks"][method] = {
                "n_docs": ms["n_docs"],
                "sum_states": sum(ms["document_state_counts"][k]
                                  for k in STATES),
                "expected_N": spec["N"],
                "sum_equals_N": (
                    sum(ms["document_state_counts"][k] for k in STATES)
                    == spec["N"]),
                "identities": ms["invariants"],
                "occurrence_any_eq_full_plus_partial": (
                    ms["occurrence_counts"]["any"]
                    == ms["occurrence_counts"]["full"]
                    + ms["occurrence_counts"]["partial"]),
            }
        summary["datasets"][ds_name] = ds_summary
    # write per-document states
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "doc_states_all.jsonl", "w", encoding="utf-8") as fh:
        for r in all_doc_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "partial_aggregation_fixed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # print verification table
    for ds_name, ds in summary["datasets"].items():
        print("##", ds_name, "N", ds["N"])
        for m, ms in ds["methods"].items():
            st = ms["document_state_counts"]
            oc = ms["occurrence_counts"]
            icheck = ds["identity_checks"][m]
            print(
                m,
                "states", {k: st[k] for k in STATES},
                "sum_ok", icheck["sum_equals_N"],
                "| docs full/partial/any",
                ms["occurrence_document_counts"]["full"],
                ms["occurrence_document_counts"]["partial"],
                ms["occurrence_document_counts"]["any"],
                "| occ full/partial/any",
                oc["full"], oc["partial"], oc["any"],
                "| proxy_not_full occ/doc",
                oc["proxy_but_not_full_aligned"],
                ms["occurrence_document_counts"]["proxy_but_not_full_aligned"],
                "| identity", icheck["identities"],
                "occ_identity", icheck["occurrence_any_eq_full_plus_partial"],
                "| verify", ms["verification"],
            )
    print("manual_lists", json.dumps(summary["manual_lists"],
                                     ensure_ascii=False))


if __name__ == "__main__":
    main()
