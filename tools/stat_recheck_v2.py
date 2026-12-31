"""Offline statistical recheck for manuscript v2.

Reads frozen run records and saved bootstrap outputs only. Does not call any API
and does not modify any existing run, summary, or paper file.
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
from fractions import Fraction


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "analysis", "stat_recheck_v2")


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_corpus(path, split):
    docs = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("split") == split:
                docs[doc["doc_id"]] = doc
    return docs


def load_records(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def cluster_bootstrap(diff, clusters, reps=5000, seed=7):
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for doc_id, value in diff.items():
        groups[clusters[doc_id]].append(value)
    keys = list(groups)
    stats = []
    for _ in range(reps):
        sample = []
        for _ in range(len(keys)):
            sample.extend(groups[rng.choice(keys)])
        stats.append(sum(sample) / len(sample))
    stats.sort()
    mean = sum(diff.values()) / len(diff)
    lo = stats[int(0.025 * reps)]
    hi = stats[int(0.975 * reps) - 1]
    return mean, lo, hi, len(keys)


def normal_p(mean, lo, hi):
    se = (hi - lo) / (2 * 1.96)
    z = abs(mean) / se if se > 0 else 0.0
    return 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))), z, se


def exact_mcnemar_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail * (0.5 ** n))


def cluster_sign_flip_exact(diff, clusters):
    """Exact cluster-level sign-flip test using complete enumeration by DP.

    Test statistic: mean paired document difference, equivalently the
    cluster-size-weighted mean of cluster-level mean differences. Each
    vp_id cluster is a sign-flip unit. Cluster sums are integers for binary
    endpoints, so the exact null distribution over 2^C sign assignments can
    be counted without Monte Carlo sampling.
    """
    groups = collections.defaultdict(list)
    for doc_id, value in diff.items():
        groups[clusters[doc_id]].append(value)
    cluster_sums = [sum(values, Fraction(0)) for values in groups.values()]
    n_docs = len(diff)
    observed_sum = sum(cluster_sums, Fraction(0))
    observed_mean = observed_sum / n_docs
    dp = {Fraction(0): 1}
    for value in cluster_sums:
        new_dp = collections.defaultdict(int)
        for partial, count in dp.items():
            new_dp[partial + value] += count
            new_dp[partial - value] += count
        dp = new_dp
    total = 2 ** len(cluster_sums)
    exceed = sum(
        count for partial, count in dp.items()
        if abs(partial / n_docs) >= abs(observed_mean))
    p_exact = Fraction(exceed, total)
    profile = collections.Counter(
        str(float(value / len(groups[key])))
        for key, value in zip(groups.keys(), cluster_sums))
    return {
        "n_clusters": len(groups),
        "n_docs": n_docs,
        "cluster_sizes": sorted({len(v) for v in groups.values()}),
        "cluster_mean_profile": dict(sorted(profile.items())),
        "observed_sum": float(observed_sum),
        "observed_mean": float(observed_mean),
        "test_statistic": "mean paired document difference (cluster-size-weighted mean of cluster-level mean differences)",
        "sign_assignments_total": total,
        "sign_assignments_exceeding": exceed,
        "p_exact_two_sided": float(p_exact),
        "p_exact_fraction": "%d/%d" % (p_exact.numerator, p_exact.denominator),
        "seed": None,
        "seed_note": "not applicable: exact complete enumeration over all 2^C cluster sign assignments",
    }


def cluster_sign_flip_mc(diff, clusters, reps=100000, seed=20261231):
    """Monte Carlo check of the cluster-level sign-flip test."""
    groups = collections.defaultdict(list)
    for doc_id, value in diff.items():
        groups[clusters[doc_id]].append(value)
    sums = [sum(values) for values in groups.values()]
    n_docs = len(diff)
    observed = abs(sum(sums) / n_docs)
    rng = random.Random(seed)
    exceed = 0
    for _ in range(reps):
        stat = 0.0
        for value in sums:
            stat += value if rng.getrandbits(1) else -value
        if abs(stat / n_docs) >= observed - 1e-12:
            exceed += 1
    return {
        "reps": reps,
        "seed": seed,
        "exceedances": exceed,
        "p_plus_one": (exceed + 1) / (reps + 1),
        "resolution_floor": 1 / (reps + 1),
        "note": "Monte Carlo check only. Exact p is far below this resolution; zero exceedances is consistent with the exact value.",
    }


def holm(pvals):
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted = {}
    running = 0.0
    for index, (name, p) in enumerate(ordered):
        value = min(1.0, p * (m - index))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def p_to_log_string(p):
    if p == 0.0:
        return "0.0"
    return "%.6e (log10=%.3f)" % (p, math.log10(p))


def self_built_realner_test():
    run = os.path.join(
        ROOT, "runs", "20261230T185606_test100_realner_frozen_api")
    corpus = load_corpus(
        os.path.join(ROOT, "data", "pre", "pre_corpus_v3.jsonl"), "test")
    rows = load_records(os.path.join(run, "records.jsonl"))
    by = {(r["doc_id"], r["method"]): r for r in rows}
    methods = ["fixed_typed_mask", "single_op_pseudonymize",
               "multi_op_no_audit", "amo_deid_no_safety_net"]
    clusters = {doc_id: doc.get("vp_id", doc_id)
                for doc_id, doc in corpus.items()}
    tests = {}
    for base in methods:
        key = "doc_hard_leak"
        diff = {
            doc_id: (by[(doc_id, "amo_deid")]["metrics"][key]
                     - by[(doc_id, base)]["metrics"][key])
            for doc_id in corpus
            if (doc_id, base) in by and (doc_id, "amo_deid") in by}
        mean, lo, hi, n_clusters = cluster_bootstrap(
            diff, clusters, reps=5000, seed=7)
        p_unrounded, z_unrounded, se_unrounded = normal_p(mean, lo, hi)
        p_legacy, z_legacy, se_legacy = normal_p(
            round(mean, 4), round(lo, 4), round(hi, 4))
        cells = collections.Counter()
        for doc_id in diff:
            cells[(by[(doc_id, base)]["metrics"][key],
                   by[(doc_id, "amo_deid")]["metrics"][key])] += 1
        b = cells[(1.0, 0.0)]
        c = cells[(0.0, 1.0)]
        cluster_test = cluster_sign_flip_exact(diff, clusters)
        cluster_test["mc_check"] = cluster_sign_flip_mc(diff, clusters)
        tests[base] = {
            "n_docs": len(diff),
            "n_clusters": n_clusters,
            "transitions": {
                "improved": b, "worsened": c,
                "both_leak": cells[(1.0, 1.0)],
                "both_clean": cells[(0.0, 0.0)]},
            "mean": mean,
            "ci95_unrounded": [lo, hi],
            "cluster_sign_flip_exact": cluster_test,
            "normal_approx_two_sided": {
                "se_plugin_unrounded": se_unrounded,
                "z_unrounded": z_unrounded,
                "raw_p_unrounded": p_unrounded,
                "raw_p_legacy_rounded": p_legacy,
                "legacy_rounded_mean_ci": [
                    round(mean, 4), round(lo, 4), round(hi, 4)],
                "legacy_rounded_z": z_legacy,
                "legacy_rounded_se": se_legacy,
            },
            "exact_mcnemar_two_sided_doc_hard_leak": exact_mcnemar_two_sided(
                b, c),
        }
    family = ["fixed_typed_mask", "single_op_pseudonymize",
              "multi_op_no_audit"]
    raw_cluster = {
        name: tests[name]["cluster_sign_flip_exact"]["p_exact_two_sided"]
        for name in family}
    raw_unrounded = {
        name: tests[name]["normal_approx_two_sided"]["raw_p_unrounded"]
        for name in family}
    raw_legacy = {
        name: tests[name]["normal_approx_two_sided"]["raw_p_legacy_rounded"]
        for name in family}
    raw_exact = {
        name: tests[name]["exact_mcnemar_two_sided_doc_hard_leak"]
        for name in family}
    return {
        "run": "runs/20261230T185606_test100_realner_frozen_api",
        "primary_privacy_evidence": "vp_id cluster-level paired percentile bootstrap 95% CI; exact cluster-level sign-flip permutation p as the primary p-value when a p-value is reported",
        "analysis_roles": {
            "primary_privacy_evidence": "vp_id cluster paired bootstrap 95% CI",
            "primary_inferential_test": "exact cluster-level sign-flip permutation test (two-sided; vp_id sign-flip units; complete enumeration over 2^50 assignments; Holm over three comparisons)",
            "sensitivity": [
                "CI-derived SE + two-sided normal approximation (ignores clustering of documents within vp_id)",
                "unclustered document-level exact two-sided McNemar (ignores clustering; sensitivity only)"],
            "descriptive": "per-document paired differences, transitions, and per-method endpoint rates",
        },
        "bootstrap": {
            "B": 5000, "seed": 7, "cluster": "vp_id",
            "n_clusters": 50,
            "ci": "percentile; sorted stats[int(0.025*B)] to stats[int(0.975*B)-1]",
            "resampling": "sample 50 vp clusters with replacement; concatenate all docs; mean of per-doc differences",
        },
        "tests": tests,
        "holm": {
            "family_comparisons": family,
            "endpoint": "doc_hard_leak",
            "raw_p_cluster_sign_flip_primary": raw_cluster,
            "adjusted_p_cluster_sign_flip_primary": holm(raw_cluster),
            "raw_p_normal_approx_sensitivity": raw_unrounded,
            "adjusted_p_normal_approx_sensitivity": holm(raw_unrounded),
            "raw_p_normal_approx_legacy_rounded_sensitivity": raw_legacy,
            "adjusted_p_normal_approx_legacy_rounded_sensitivity": holm(raw_legacy),
            "raw_p_exact_mcnemar_unclustered_sensitivity": raw_exact,
            "adjusted_p_exact_mcnemar_unclustered_sensitivity": holm(raw_exact),
        },
    }


def asq_phi():
    run = os.path.join(ROOT, "runs", "20261230T164015_asq1051_v1_api")
    rows = load_records(os.path.join(run, "records.jsonl"))
    by = {(r["doc_id"], r["method"]): r for r in rows
          if r.get("status") == "ok"}
    docs = sorted({r["doc_id"] for r in rows if r["method"] == "amo_deid"})
    family = ["fixed_typed_mask", "single_op_pseudonymize",
              "multi_op_no_audit"]
    tests = {}
    for base in family:
        cells = collections.Counter()
        for doc_id in docs:
            cells[(by[(doc_id, base)]["metrics"]["doc_hard_leak"],
                   by[(doc_id, "amo_deid")]["metrics"]["doc_hard_leak"])] += 1
        b = cells[(1.0, 0.0)]
        c = cells[(0.0, 1.0)]
        tests[base] = {
            "n_docs": len(docs),
            "transitions": {
                "improved": b, "worsened": c,
                "both_leak": cells[(1.0, 1.0)],
                "both_clean": cells[(0.0, 0.0)]},
            "exact_mcnemar_two_sided_raw_p": exact_mcnemar_two_sided(b, c),
            "exact_form": "2 * 0.5^(b+c) when min(b,c)=0",
        }
    raw = {name: tests[name]["exact_mcnemar_two_sided_raw_p"]
           for name in family}
    adjusted = holm(raw)
    stats = load_json(os.path.join(
        ROOT, "analysis", "asq1051", "stats.json"))
    bootstrap_ci = {}
    for base in family:
        bootstrap_ci[base] = {}
        for endpoint in ("leak", "direct", "quasi"):
            key = "{}|{}|all".format(base, endpoint)
            bootstrap_ci[base][endpoint] = stats["bootstrap"].get(key)
    return {
        "run": "runs/20261230T164015_asq1051_v1_api",
        "n_docs": len(docs),
        "p_method": "exact two-sided McNemar test on paired binary doc_hard_leak (no saved p in original ASQ output; old p~0 was not traceable)",
        "family_comparisons": family,
        "endpoint": "doc_hard_leak",
        "tests": tests,
        "raw_p": raw,
        "holm_adjusted_p": adjusted,
        "bootstrap_ci_from_saved_stats": bootstrap_ci,
        "bootstrap_ci_source": "analysis/asq1051/stats.json",
        "note": "CIs remain the saved document-level paired bootstrap percentile CIs (B=5000, seed=7); p values are exact McNemar, not bootstrap counts.",
    }


def tab_finite_p():
    path = os.path.join(ROOT, "paper", "tab_bootstrap_b5000.json")
    data = load_json(path)
    B = int(data["replicates"])
    test = data["categories"]["test"]["comparisons"]
    metrics = ["token_f1", "recall_direct", "recall_quasi"]
    old_values = {}
    new_one_sided = {}
    new_two_sided = {}
    for comp, payload in sorted(test.items()):
        old_values[comp] = {}
        new_one_sided[comp] = {}
        new_two_sided[comp] = {}
        for metric in metrics:
            old_p = payload["metrics"][metric][
                "pooled_bootstrap_p_two_sided"]
            old_values[comp][metric] = old_p
            if old_p == 0.0:
                min_count = 0
            elif old_p >= 1.0:
                min_count = B // 2
            else:
                # Old p = 2 * min_count / B. Recover the minimum count
                # under the old formula for transparency.
                min_count = round(old_p * B / 2.0)
            one_sided = min(1.0, (min_count + 1) / (B + 1))
            two_sided = min(1.0, 2.0 * (min_count + 1) / (B + 1))
            new_one_sided[comp][metric] = one_sided
            new_two_sided[comp][metric] = two_sided
    return {
        "source": "paper/tab_bootstrap_b5000.json",
        "B": B,
        "seed": data.get("seed"),
        "p_method": "document/case-level paired bootstrap count; old code used 2*min(mean(boot<=0),mean(boot>=0)); when one side has zero exceedances, one-sided add-one correction is (0+1)/(B+1)=1/5001=0.00019996, and the doubled two-sided form is 2*(0+1)/(B+1)=2/5001=0.000399920.",
        "old_p_values": old_values,
        "new_finite_p_one_sided": new_one_sided,
        "new_finite_p_two_sided": new_two_sided,
        "zero_count_example": {
            "one_sided_add_one": 1.0 / (B + 1),
            "two_sided_doubled_add_one": 2.0 / (B + 1),
        },
        "note": "TAB main text reports paired percentile 95% CIs only and adds no p value. Old stored two-sided 0.0 must not be reported as a p value. These corrected values are descriptive resolution bounds, not multiplicity-adjusted confirmatory tests.",
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    result = {
        "policy": "offline read-only recheck; no API; no frozen file modified",
        "self_built_realner_test": self_built_realner_test(),
        "asq_phi": asq_phi(),
        "tab": tab_finite_p(),
    }
    out_json = os.path.join(OUT_DIR, "stat_recheck_v2.json")
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    md = []
    md.append("# Offline statistical recheck v2")
    md.append("")
    sb = result["self_built_realner_test"]
    md.append("## Self-built real-NER test: primary cluster-level analysis and sensitivity analyses")
    md.append("")
    md.append("**Primary privacy evidence:** vp_id cluster paired percentile bootstrap 95% CI (B=5000, seed=7, 50 clusters).")
    md.append("")
    md.append("**Primary p-value when reported:** exact cluster-level sign-flip permutation test; permutation unit = vp_id cluster; test statistic = mean paired document difference (cluster-size-weighted mean of cluster-level means); two-sided p = P(|T*| >= |T_obs|); complete enumeration over 2^50 cluster sign assignments (seed not applicable).")
    md.append("")
    md.append("| comparison | mean | 95% CI | cluster sign-flip raw p | cluster sign-flip Holm p | MC check (B=100000, seed=20261231) |")
    md.append("|---|---:|---|---:|---:|---|")
    for name in ["fixed_typed_mask", "single_op_pseudonymize",
                 "multi_op_no_audit"]:
        t = sb["tests"][name]
        cs = t["cluster_sign_flip_exact"]
        mc = cs["mc_check"]
        md.append("| {} | {:.6f} | [{:.6f}, {:.6f}] | {} ({}) | {} | {} exceedances / {} reps; +1 p={:.6g} |".format(
            name, t["mean"], t["ci95_unrounded"][0],
            t["ci95_unrounded"][1], cs["p_exact_fraction"],
            p_to_log_string(cs["p_exact_two_sided"]),
            p_to_log_string(sb["holm"]["adjusted_p_cluster_sign_flip_primary"][name]),
            mc["exceedances"], mc["reps"], mc["p_plus_one"]))
    md.append("")
    md.append("Cluster sign-flip Holm family: AMO-DeID vs fixed_typed_mask, single_op_pseudonymize, multi_op_no_audit; endpoint `doc_hard_leak`.")
    md.append("")
    md.append("**Sensitivity only (not cluster-adjusted):** CI-derived SE + two-sided normal approximation; and ordinary unclustered document-level exact two-sided McNemar. Both ignore clustering of documents within vp_id.")
    md.append("")
    md.append("| comparison | normal-approx raw p | normal-approx Holm p | unclustered McNemar raw p | unclustered McNemar Holm p |")
    md.append("|---|---:|---:|---:|---:|")
    for name in ["fixed_typed_mask", "single_op_pseudonymize",
                 "multi_op_no_audit"]:
        t = sb["tests"][name]
        n = t["normal_approx_two_sided"]
        md.append("| {} | {} | {} | {} | {} |".format(
            name, p_to_log_string(n["raw_p_unrounded"]),
            p_to_log_string(sb["holm"]["adjusted_p_normal_approx_sensitivity"][name]),
            p_to_log_string(t["exact_mcnemar_two_sided_doc_hard_leak"]),
            p_to_log_string(sb["holm"]["adjusted_p_exact_mcnemar_unclustered_sensitivity"][name])))
    md.append("")
    md.append("Normal-approx legacy-rounded Holm p: " + ", ".join(
        "%s=%s" % (k, p_to_log_string(v))
        for k, v in sb["holm"]["adjusted_p_normal_approx_legacy_rounded_sensitivity"].items()))
    md.append("")
    asq = result["asq_phi"]
    md.append("## ASQ-PHI: exact McNemar (primary; independent documents)")
    md.append("")
    md.append("b=755 improved, c=0 worsened in each of the three main comparisons.")
    md.append("Raw exact two-sided p = 2^-754 = %s; Holm-adjusted (family of 3) = %s." % (
        p_to_log_string(asq["raw_p"]["fixed_typed_mask"]),
        p_to_log_string(asq["holm_adjusted_p"]["fixed_typed_mask"])))
    md.append("")
    tab = result["tab"]
    md.append("## TAB test: descriptive paired CI only; finite-sample p bounds not reported")
    md.append("")
    md.append("B=%d, seed=%s. For zero exceedances on one side: one-sided add-one = 1/(B+1) = %.9f; doubled two-sided = 2/(B+1) = %.9f. TAB main text reports paired percentile 95%% CIs only." % (
        tab["B"], tab["seed"],
        tab["zero_count_example"]["one_sided_add_one"],
        tab["zero_count_example"]["two_sided_doubled_add_one"]))
    md.append("")
    md.append("C/D remains at the floor 1.0 in the old two-sided formula; no p value is used as a confirmatory TAB claim.")
    out_md = os.path.join(OUT_DIR, "stat_recheck_v2.md")
    with open(out_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md) + "\n")
    print("wrote", out_json, out_md)


if __name__ == "__main__":
    main()
