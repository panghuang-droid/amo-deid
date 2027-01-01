# Supplementary Material

**Article:** Structured LLM Audit with Deterministic Guardrails for Sensitive-Span Recovery in De-Identification

Note on references: Reference numbers [1]–[25] follow the main article. Supplementary tables are generated from frozen evaluation outputs; no new experiments or API calls were performed for this supplement.

## Supplementary Note S1. Statistical sensitivity, stability, and bootstrap resolution

### S1.1 Role of the primary and sensitivity analyses

**Self-built real-NER test.** The primary privacy evidence is the `vp_id` cluster paired percentile bootstrap 95% CI (B=5,000, seed=7, 50 clusters). When a primary p-value is reported, it is the exact two-sided cluster-level sign-flip permutation test (permutation unit: `vp_id` cluster; test statistic: mean paired document difference; all `2^50` sign-flip assignments enumerated by dynamic programming; no seed is applicable; Holm family: AMO-DeID vs `fixed_typed_mask`, `single_op_pseudonymize`, `multi_op_no_audit`, endpoint `doc_hard_leak`). The exact raw p-values are `1/2^26` (vs fixed) and `1/2^27` (vs single and multi); all three Holm-adjusted values are `3/2^27 = 2.2351741791e-08`. A Monte Carlo check with B=100,000 and seed 20261231 produced zero exceedances, consistent with the exact p-values being below the check's `1/100,001` resolution. The paired bootstrap uses 0-based order statistics at indices 125 and 4,874 with no interpolation; single-method doc_hard_leak intervals in Tables S3 and S4 are Wilson score 95% CIs, distinct from paired bootstrap intervals.

The following two analyses are **sensitivity analyses only**:

The CI-derived normal approximation uses the cluster-bootstrap interval but additionally assumes a symmetric, approximately normal sampling distribution. The ordinary document-level McNemar test ignores within-patient clustering. Both are sensitivity analyses.

**ASQ-PHI.** Documents are treated as independent units; the primary p-value is the exact two-sided McNemar test on paired binary `doc_hard_leak` for the three comparisons, with Holm adjustment over the family of three. Each comparison has 755 improved and 0 worsened documents; raw `p = 2^−754 = 1.0553178144e−227`; Holm-adjusted `p = 3 × 2^−754 = 3.1659534432e−227`.

**TAB.** Inference is descriptive: paired 95% percentile CIs are reported and no p-values are reported. There is no Holm-adjusted confirmatory family. The B=5,000 paired bootstrap uses seed 20261230. Table S2 reports the B=1,000 versus B=5,000 stability comparison from the frozen outputs.

### Table S1. Self-built real-NER test sensitivity analyses (not cluster-adjusted primary tests)

| Comparison (AMO-DeID vs) | Normal-approx raw p | Normal-approx Holm p | Unclustered McNemar b/c | Unclustered McNemar raw p | Unclustered McNemar Holm p |
| --- | --- | --- | --- | --- | --- |
| fixed_typed_mask | 3.1945557311e-12 | 3.1945557311e-12 | 32 / 0 | 4.6566129e-10 | 6.9849193e-10 |
| single_op_pseudonymize | 6.6391336873e-13 | 1.9917401062e-12 | 33 / 0 | 2.3283064e-10 | 6.9849193e-10 |
| multi_op_no_audit | 6.6391336873e-13 | 1.9917401062e-12 | 33 / 0 | 2.3283064e-10 | 6.9849193e-10 |

Normal approximation: `SE = (CI_upper − CI_lower)/(2 × 1.96)`, `z = |mean|/SE`, `p = 2(1 − Φ(|z|))`, using the `vp_id` cluster-bootstrap CI; it is not a bootstrap-count p-value and is not an unclustered interval. It additionally assumes a symmetric, approximately normal sampling distribution. Unclustered McNemar: exact two-sided McNemar on paired binary `doc_hard_leak` (b=improved, c=worsened), treating the 100 documents as independent; it ignores within-`vp_id` clustering. The primary analysis remains the `vp_id` cluster bootstrap CI and the exact cluster-level sign-flip test (Section 4.7 of the main article).

### Table S2. TAB test bootstrap stability, B=1,000 versus B=5,000 (seed=20261230)

| Comparison | Metric | B=1,000 Δ [95% CI] | B=5,000 Δ [95% CI] | Max CI endpoint shift | Same CI-exclusion conclusion |
| --- | --- | --- | --- | --- | --- |
| amo_deid vs fixed_typed_mask | token_f1 | 0.059810 [0.049862, 0.070446] | 0.059810 [0.049928, 0.070784] | 0.000338 | Yes |
| amo_deid vs fixed_typed_mask | recall_direct | 0.078652 [0.040569, 0.121623] | 0.078652 [0.043435, 0.119784] | 0.002866 | Yes |
| amo_deid vs fixed_typed_mask | recall_quasi | 0.171260 [0.141706, 0.201595] | 0.171260 [0.141748, 0.203218] | 0.001623 | Yes |
| amo_deid vs fixed_delete | token_f1 | 0.059810 [0.049652, 0.070565] | 0.059810 [0.049902, 0.070990] | 0.000425 | Yes |
| amo_deid vs fixed_delete | recall_direct | 0.078652 [0.038827, 0.122551] | 0.078652 [0.043292, 0.117704] | 0.004847 | Yes |
| amo_deid vs fixed_delete | recall_quasi | 0.171260 [0.142709, 0.203778] | 0.171260 [0.142323, 0.203756] | 0.000386 | Yes |
| amo_deid vs single_op_pseudonymize | token_f1 | 0.059402 [0.049346, 0.070413] | 0.059402 [0.049383, 0.070308] | 0.000105 | Yes |
| amo_deid vs single_op_pseudonymize | recall_direct | 0.078652 [0.042708, 0.119024] | 0.078652 [0.043513, 0.117543] | 0.001481 | Yes |
| amo_deid vs single_op_pseudonymize | recall_quasi | 0.171260 [0.142149, 0.202382] | 0.171260 [0.142179, 0.202887] | 0.000505 | Yes |
| amo_deid vs multi_op_no_audit | token_f1 | 0.059810 [0.049858, 0.070296] | 0.059810 [0.049723, 0.070540] | 0.000244 | Yes |
| amo_deid vs multi_op_no_audit | recall_direct | 0.078652 [0.041982, 0.118052] | 0.078652 [0.042113, 0.118227] | 0.000175 | Yes |
| amo_deid vs multi_op_no_audit | recall_quasi | 0.171260 [0.141663, 0.201324] | 0.171260 [0.142045, 0.202573] | 0.001249 | Yes |
| amo_deid vs amo_deid_no_safety_net | token_f1 | 0.000000 [0.000000, 0.000000] | 0.000000 [0.000000, 0.000000] | 0.000000 | Yes |
| amo_deid vs amo_deid_no_safety_net | recall_direct | 0.000000 [0.000000, 0.000000] | 0.000000 [0.000000, 0.000000] | 0.000000 | Yes |
| amo_deid vs amo_deid_no_safety_net | recall_quasi | 0.000000 [0.000000, 0.000000] | 0.000000 [0.000000, 0.000000] | 0.000000 | Yes |

Maximum absolute CI endpoint shift across all categories/comparisons/metrics was 0.004953, observed for dev_engineering / amo_deid_vs_fixed_delete / recall_quasi (B=1,000 lower 0.119230 versus B=5,000 lower 0.114277); all point estimates were unchanged and zero CI-exclusion conclusions changed. The dev_engineering rows are not shown in this table; the maximum shift of 0.004953 quoted above refers to that 50-document engineering-debugging subset. The maximum shift among the TAB test rows shown here was 0.004847. This largest TAB-test shift was for fixed_delete / recall_direct. dev_engineering is a 50-document engineering debugging subset drawn from TAB dev, not an independent validation set.

### S1.2 TAB finite-sample resolution note (descriptive; no p-values reported)

TAB inference in the main article uses paired percentile 95% CIs only. For the empirical bootstrap count with B=5,000, a zero count on one side would give a one-sided add-one corrected value of `1/(B+1) = 1/5001 = 0.000199960`; the doubled two-sided form is `2/(B+1) = 2/5001 = 0.000399920`. Because the main article reports no TAB p-values, these finite-sample bounds are resolution notes, not confirmatory tests, and no multiplicity-adjusted TAB claim is made.

## Supplementary Note S2. Additional results and full accounting tables

### Table S3. Rule-detector dev/test results (n=100 each; dictionary-proxy utility only)

| Split | Method | doc_hard_leak (95% Wilson CI) | Direct residual | Quasi residual | Hard-negative altered | Proxy IE F1 |
| --- | --- | --- | --- | --- | --- | --- |
| dev | fixed/single/multi | 0.560 [0.462, 0.653] | 0.1437 | 0.3783 | 0.0067 | 0.9829 |
| dev | C / D | 0.190 [0.125, 0.278] | 0.0467 | 0.3292 | 0.0167 | 0.9829 |
| test | fixed | 0.650 [0.553, 0.736] | 0.1744 | 0.3917 | 0.0233 | 0.9843 |
| test | single / multi | 0.660 [0.563, 0.745] | 0.1784 | 0.3917 | 0.0233 | 0.9843 |
| test | C / D | 0.330 [0.246, 0.427] | 0.0646 | 0.3125 | 0.0333 | 0.9843 |

Rule-detector runs have no strict/lenient real-IE result; the proxy F1 is non-discriminative and is not evidence of clinical utility preservation. On the rule test, 87 candidates were accepted and covered 76 initially missed gold spans under the earlier same-text no-overlap definition (dev: 71 accepted, 67 covered); 3 test candidates were overlap-rejected and 0 invalid. Rule-test candidates are not part of the occurrence-aware Table S6 accounting. Single-method doc_hard_leak intervals in Table S3 are Wilson score 95% CIs; paired comparisons use the paired bootstrap intervals described in Section 4.7 of the main article.

### Table S4. Real-NER dev results (n=100; frozen dev, not the primary test)

| Method | doc_hard_leak (95% Wilson CI) | Direct residual | Quasi residual | Hard-negative altered | Strict IE F1 | Lenient IE F1 | Accepted new spans |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw_undeidentified | — | — | — | — | 0.6898 | 0.9211 | 0 |
| fixed_typed_mask | 0.450 [0.356, 0.548] | 0.1085 | 0.3750 | 0.0167 | 0.7626 | 0.9343 | 0 |
| single_op_pseudonymize | 0.450 [0.356, 0.548] | 0.1085 | 0.3875 | 0.0167 | 0.6832 | 0.9210 | 0 |
| multi_op_no_audit | 0.450 [0.356, 0.548] | 0.1085 | 0.3875 | 0.0167 | 0.7009 | 0.9300 | 0 |
| amo_deid_no_safety_net (C) | 0.150 [0.093, 0.233] | 0.0594 | 0.3200 | 0.0167 | 0.7017 | 0.9238 | 53 |
| amo_deid (D) | 0.130 [0.078, 0.210] | 0.0394 | 0.3200 | 0.0167 | 0.7017 | 0.9238 | 55 |

Two C documents (`pre_00235`, `pre_00445`) ended in controlled failure because of invalid JSON; the full C/D dev difference (0.150 vs 0.130) is an availability difference. On the 98 trace-consistent documents, both C and D had `doc_hard_leak` 0.1327. Single-method doc_hard_leak intervals in Table S4 are Wilson score 95% CIs; paired comparisons use the paired cluster-bootstrap intervals described in Section 4.7 of the main article.

### Table S5. TAB dev and train complete-case results (official TAB metrics)

| Split | Method | Token recall | Mention recall | Token precision | Token F1 | DIRECT recall | QUASI recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev (127) | fixed/single/multi/fixed_delete | 0.6940 | 0.6061 | 0.6140 | 0.6516 | 0.8616 | 0.5960 |
| dev (127) | C / D | 0.8013 | 0.7495 | 0.6440 | 0.7141 | 0.9542 | 0.7583 |
| train complete-case (1,012) | fixed | 0.6927 | 0.5902 | 0.6466 | 0.6689 | 0.8610 | 0.6067 |
| train complete-case (1,012) | single | 0.6925 | 0.5898 | 0.6473 | 0.6691 | 0.8610 | 0.6067 |
| train complete-case (1,012) | multi | 0.6926 | 0.5902 | 0.6466 | 0.6688 | 0.8610 | 0.6067 |
| train complete-case (1,012) | C / D | 0.7502 | 0.6727 | 0.6560 | 0.7000 | 0.9168 | 0.7092 |

The 50-document `engineering-dev` subset (drawn from TAB dev) was used only for engineering debugging, not as an independent validation set. TAB dev and train complete-case results are auxiliary; TAB test is the primary transfer result.

NO_MASK diagnostics (dev and train complete-case). These mention-level diagnostics use original gold TAB mentions accumulated across annotators (micro counts), and a mention is counted as altered when any changed output span overlaps its original interval (span_start < mention_end and span_end > mention_start), without requiring full containment. On TAB dev, C/D altered 5,848/9,162 (0.6383) gold NO_MASK mentions versus 5,598/9,162 (0.6110) for fixed baselines; confidential NO_MASK mentions altered were 64/285 (0.2246) versus 60/285 (0.2105); confidential-required mentions untouched were 452/810 (0.5580) versus 567/810 (0.7000). On train complete-case, the corresponding counts were 19,695/31,104 (0.6332) versus 18,777/31,104 (0.6037); 257/1,169 (0.2198) versus 248/1,169 (0.2121); and 1,598/2,260 (0.7071) versus 1,677/2,260 (0.7420). These are gold-annotation diagnostics, not compliance claims.

### Table S6. Full candidate-quality accounting

| Source (split) | Proposed | Accepted | Exact | Type mismatch | Boundary | Partial | derived_unjudgeable | Non-PHI | Misadd | Overlap rejected | Invalid span | Duplicate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Self-built real-NER (test, 100) | 178 | 104 | 52 | 7 | 2 | — | 43 | 0 | — | 74 | 0 | 0 |
| ASQ-PHI (1,051) | 1,774 | 1,764 | 1,321 | 229 | 108 | — | 11 | 95 | — | 10 | 0 | 0 |
| TAB (test, 127) | 985 | 805 | 602 | — | — | 159 | — | — | 44 | 170 | 10 | 0 |
| TAB (dev, 127) | 1,064 | 837 | 669 | — | — | 142 | — | — | 26 | 220 | 7 | 0 |
| TAB (train complete-case, 1,012) | 8,219 | 6,079 | 3,867 | — | — | 1,334 | — | — | 878 | 2,104 | 36 | 0 |

Notes. Self-built and ASQ labels are defined in Section 3.4 of the main article: exact_typed, exact_type_mismatch, and boundary_extend are evaluated against original gold; derived_unjudgeable means the accepted surface is absent from the original document or cannot be mapped back to it (present only in current state or unmappable), and is not classified as a semantic error; non-PHI means the surface occurs in the original text without an overlapping gold span. Acceptance itself uses current-state validation rules. ASQ has 1,321 exact typed, 229 type mismatches (219 HOSPITAL vs gold GEOGRAPHIC_LOCATION), 108 boundary extensions, 11 derived_unjudgeable spans, and 95 non-PHI candidates; the 53 hard-negative non-gold candidate spans are distributed across 51 hard-negative documents and are audit-specific, separate from the 154 hard-negative documents altered under the shared policy (153 AGE-driven and 1 involving HOSPITAL). For TAB, counts are occurrence-aligned (test 602 exact / 159 partial / 44 misadd; the earlier text-level test counts 611/150/44 are retained for comparison). Dev and train complete-case totals are 837 accepted (669 exact + 142 partial + 26 misadd) and 6,079 accepted (3,867 + 1,334 + 878), respectively. Engineering-dev contributed 398 proposed and 301 accepted candidates; the remaining dev documents contributed 666 proposed and 536 accepted. Acceptance and rejection counts come from frozen summaries; occurrence-aware quality labels were recomputed offline from frozen logs and original annotations, without new API calls or model outputs.

### Table S7. TAB coverage and failure accounting

| Split | Docs | Planned method-docs | Present | Successful | Failed | Missing | Paired trace | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,014 | 6,084 | 6,082 | 6,080 | 2 | 2 | 1,012 | incomplete |
| dev | 127 | 762 | 762 | 762 | 0 | 0 | 127 | complete |
| test | 127 | 762 | 762 | 762 | 0 | 0 | 127 | complete |
| overall | 1,268 | 7,608 | 7,606 | 7,604 | 2 | 2 | 1,266/1,268 | incomplete |

Both failures are train documents (`001-70931`, `001-96951`) in condition C with `finish_reason=length`. Condition D was not synthesized for them, and no further retry was made. Test and dev are complete at 127/127 for all six methods.

### Table S8. TAB frozen-price cost accounting

| TAB phase | Attempts | Accounted calls | Prompt tokens | Completion tokens | Frozen-price estimate (CNY) |
| --- | --- | --- | --- | --- | --- |
| original partial before resume | 2,348 | 2,288 | 8,052,128 | 2,843,471 | 13.739070 |
| authorized resume API phase | 249 | 249 | 619,723 | 305,499 | 1.230721 |
| offline D replay | 0 | 0 | 0 | 0 | 0.000000 |
| cumulative full task | 2,597 | 2,537 | 8,671,851 | 3,148,970 | 14.969791 |
| prior engineering debugging (separate) | 176 | 176 | 554,540 | 427,376 | 1.409292 |

All CNY values are frozen-price estimates (CNY 1/2 per million prompt/completion tokens), not provider invoices. The cumulative full-task estimate is below the frozen caps of 2,800 calls and CNY 20; prior engineering debugging is excluded from the cumulative total. Attempts include failed requests; accounted calls are the actual recorded charge units used for budget accounting.

### Table S9. Complete paired bootstrap table for TAB train complete-case, dev, and test

The table below contains all rows of the frozen TAB paired bootstrap output for train complete-case, dev, and test (90 rows; including the zero-difference C/D comparisons). The empirical bootstrap p-value column from the raw output is intentionally omitted because no TAB p-values are reported; estimates and 95% percentile CIs are shown as stored. `method_a` and `method_b` are the compared methods (`method_a - method_b`); `n_docs` is 1,012 for train complete-case, 127 for dev, and 127 for test.

| Split | Comparison | Metric | n | Method A | Method B | A pooled | B pooled | Pooled Δ [95% CI] | Per-doc mean Δ [95% CI] | B | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train cc | amo_deid_no_safety_net | token_recall | 1012 | amo_deid | amo_deid_no_safety_net | 0.750197 | 0.750197 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| train cc | amo_deid_no_safety_net | mention_recall | 1012 | amo_deid | amo_deid_no_safety_net | 0.672698 | 0.672698 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| train cc | amo_deid_no_safety_net | token_precision | 1012 | amo_deid | amo_deid_no_safety_net | 0.656046 | 0.656046 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| train cc | amo_deid_no_safety_net | token_f1 | 1012 | amo_deid | amo_deid_no_safety_net | 0.69997 | 0.69997 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| train cc | amo_deid_no_safety_net | recall_direct | 1012 | amo_deid | amo_deid_no_safety_net | 0.916839 | 0.916839 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| train cc | amo_deid_no_safety_net | recall_quasi | 1012 | amo_deid | amo_deid_no_safety_net | 0.709218 | 0.709218 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| train cc | fixed_delete | token_recall | 1012 | amo_deid | fixed_delete | 0.750197 | 0.692656 | 0.05754 [0.053344, 0.061851] | 0.064592 [0.061161, 0.068022] | 5000 | 20261230 |
| train cc | fixed_delete | mention_recall | 1012 | amo_deid | fixed_delete | 0.672698 | 0.590246 | 0.082452 [0.077225, 0.087848] | 0.099668 [0.094987, 0.104241] | 5000 | 20261230 |
| train cc | fixed_delete | token_precision | 1012 | amo_deid | fixed_delete | 0.656046 | 0.646625 | 0.009421 [0.007024, 0.011582] | 0.01277 [0.011082, 0.01444] | 5000 | 20261230 |
| train cc | fixed_delete | token_f1 | 1012 | amo_deid | fixed_delete | 0.69997 | 0.66885 | 0.03112 [0.028519, 0.03371] | 0.035378 [0.033146, 0.037662] | 5000 | 20261230 |
| train cc | fixed_delete | recall_direct | 1012 | amo_deid | fixed_delete | 0.916839 | 0.860985 | 0.055854 [0.045845, 0.066334] | 0.058195 [0.048122, 0.068483] | 5000 | 20261230 |
| train cc | fixed_delete | recall_quasi | 1012 | amo_deid | fixed_delete | 0.709218 | 0.606694 | 0.102525 [0.096009, 0.109244] | 0.11496 [0.109674, 0.12041] | 5000 | 20261230 |
| train cc | fixed_typed_mask | token_recall | 1012 | amo_deid | fixed_typed_mask | 0.750197 | 0.692656 | 0.05754 [0.053133, 0.061865] | 0.064592 [0.061157, 0.067953] | 5000 | 20261230 |
| train cc | fixed_typed_mask | mention_recall | 1012 | amo_deid | fixed_typed_mask | 0.672698 | 0.590246 | 0.082452 [0.077194, 0.08765] | 0.099668 [0.095092, 0.104244] | 5000 | 20261230 |
| train cc | fixed_typed_mask | token_precision | 1012 | amo_deid | fixed_typed_mask | 0.656046 | 0.646625 | 0.009421 [0.007016, 0.011614] | 0.01277 [0.011064, 0.014468] | 5000 | 20261230 |
| train cc | fixed_typed_mask | token_f1 | 1012 | amo_deid | fixed_typed_mask | 0.69997 | 0.66885 | 0.03112 [0.028492, 0.033733] | 0.035378 [0.033127, 0.037543] | 5000 | 20261230 |
| train cc | fixed_typed_mask | recall_direct | 1012 | amo_deid | fixed_typed_mask | 0.916839 | 0.860985 | 0.055854 [0.046094, 0.066722] | 0.058195 [0.048369, 0.068441] | 5000 | 20261230 |
| train cc | fixed_typed_mask | recall_quasi | 1012 | amo_deid | fixed_typed_mask | 0.709218 | 0.606694 | 0.102525 [0.095905, 0.109097] | 0.11496 [0.109533, 0.120283] | 5000 | 20261230 |
| train cc | multi_op_no_audit | token_recall | 1012 | amo_deid | multi_op_no_audit | 0.750197 | 0.692639 | 0.057557 [0.053424, 0.061828] | 0.064601 [0.061213, 0.06792] | 5000 | 20261230 |
| train cc | multi_op_no_audit | mention_recall | 1012 | amo_deid | multi_op_no_audit | 0.672698 | 0.590231 | 0.082467 [0.077345, 0.087809] | 0.099676 [0.095048, 0.104137] | 5000 | 20261230 |
| train cc | multi_op_no_audit | token_precision | 1012 | amo_deid | multi_op_no_audit | 0.656046 | 0.646619 | 0.009427 [0.00707, 0.01164] | 0.012776 [0.011127, 0.0144] | 5000 | 20261230 |
| train cc | multi_op_no_audit | token_f1 | 1012 | amo_deid | multi_op_no_audit | 0.69997 | 0.668839 | 0.031131 [0.028637, 0.033724] | 0.035385 [0.03317, 0.037585] | 5000 | 20261230 |
| train cc | multi_op_no_audit | recall_direct | 1012 | amo_deid | multi_op_no_audit | 0.916839 | 0.860985 | 0.055854 [0.045709, 0.06653] | 0.058195 [0.048287, 0.068611] | 5000 | 20261230 |
| train cc | multi_op_no_audit | recall_quasi | 1012 | amo_deid | multi_op_no_audit | 0.709218 | 0.606671 | 0.102548 [0.096079, 0.109089] | 0.114974 [0.109526, 0.120159] | 5000 | 20261230 |
| train cc | single_op_pseudonymize | token_recall | 1012 | amo_deid | single_op_pseudonymize | 0.750197 | 0.69247 | 0.057727 [0.053549, 0.062111] | 0.064765 [0.06156, 0.068179] | 5000 | 20261230 |
| train cc | single_op_pseudonymize | mention_recall | 1012 | amo_deid | single_op_pseudonymize | 0.672698 | 0.589788 | 0.08291 [0.077859, 0.0882] | 0.100039 [0.09554, 0.104571] | 5000 | 20261230 |
| train cc | single_op_pseudonymize | token_precision | 1012 | amo_deid | single_op_pseudonymize | 0.656046 | 0.647304 | 0.008742 [0.006261, 0.010932] | 0.012476 [0.010867, 0.014115] | 5000 | 20261230 |
| train cc | single_op_pseudonymize | token_f1 | 1012 | amo_deid | single_op_pseudonymize | 0.69997 | 0.669125 | 0.030844 [0.028356, 0.033467] | 0.035269 [0.033114, 0.037583] | 5000 | 20261230 |
| train cc | single_op_pseudonymize | recall_direct | 1012 | amo_deid | single_op_pseudonymize | 0.916839 | 0.860985 | 0.055854 [0.045732, 0.066473] | 0.058195 [0.048141, 0.068408] | 5000 | 20261230 |
| train cc | single_op_pseudonymize | recall_quasi | 1012 | amo_deid | single_op_pseudonymize | 0.709218 | 0.606671 | 0.102548 [0.09634, 0.109174] | 0.114974 [0.109643, 0.120276] | 5000 | 20261230 |
| dev | amo_deid_no_safety_net | token_recall | 127 | amo_deid | amo_deid_no_safety_net | 0.801287 | 0.801287 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| dev | amo_deid_no_safety_net | mention_recall | 127 | amo_deid | amo_deid_no_safety_net | 0.749504 | 0.749504 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| dev | amo_deid_no_safety_net | token_precision | 127 | amo_deid | amo_deid_no_safety_net | 0.64402 | 0.64402 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| dev | amo_deid_no_safety_net | token_f1 | 127 | amo_deid | amo_deid_no_safety_net | 0.714097 | 0.714097 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| dev | amo_deid_no_safety_net | recall_direct | 127 | amo_deid | amo_deid_no_safety_net | 0.954152 | 0.954152 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| dev | amo_deid_no_safety_net | recall_quasi | 127 | amo_deid | amo_deid_no_safety_net | 0.758329 | 0.758329 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| dev | fixed_delete | token_recall | 127 | amo_deid | fixed_delete | 0.801287 | 0.693976 | 0.107311 [0.086152, 0.130015] | 0.098976 [0.085085, 0.1129] | 5000 | 20261230 |
| dev | fixed_delete | mention_recall | 127 | amo_deid | fixed_delete | 0.749504 | 0.606122 | 0.143382 [0.119192, 0.168867] | 0.143941 [0.126757, 0.160756] | 5000 | 20261230 |
| dev | fixed_delete | token_precision | 127 | amo_deid | fixed_delete | 0.64402 | 0.614022 | 0.029998 [0.021786, 0.038883] | 0.02898 [0.02324, 0.034886] | 5000 | 20261230 |
| dev | fixed_delete | token_f1 | 127 | amo_deid | fixed_delete | 0.714097 | 0.651555 | 0.062542 [0.049356, 0.076874] | 0.058011 [0.048979, 0.067113] | 5000 | 20261230 |
| dev | fixed_delete | recall_direct | 127 | amo_deid | fixed_delete | 0.954152 | 0.861592 | 0.092561 [0.054054, 0.134039] | 0.078081 [0.049553, 0.109065] | 5000 | 20261230 |
| dev | fixed_delete | recall_quasi | 127 | amo_deid | fixed_delete | 0.758329 | 0.596049 | 0.16228 [0.134711, 0.191952] | 0.162071 [0.142103, 0.18168] | 5000 | 20261230 |
| dev | fixed_typed_mask | token_recall | 127 | amo_deid | fixed_typed_mask | 0.801287 | 0.693976 | 0.107311 [0.087296, 0.129457] | 0.098976 [0.085847, 0.113044] | 5000 | 20261230 |
| dev | fixed_typed_mask | mention_recall | 127 | amo_deid | fixed_typed_mask | 0.749504 | 0.606122 | 0.143382 [0.11957, 0.168797] | 0.143941 [0.127578, 0.160925] | 5000 | 20261230 |
| dev | fixed_typed_mask | token_precision | 127 | amo_deid | fixed_typed_mask | 0.64402 | 0.614022 | 0.029998 [0.022057, 0.039079] | 0.02898 [0.023499, 0.034986] | 5000 | 20261230 |
| dev | fixed_typed_mask | token_f1 | 127 | amo_deid | fixed_typed_mask | 0.714097 | 0.651555 | 0.062542 [0.049946, 0.076585] | 0.058011 [0.049568, 0.067257] | 5000 | 20261230 |
| dev | fixed_typed_mask | recall_direct | 127 | amo_deid | fixed_typed_mask | 0.954152 | 0.861592 | 0.092561 [0.05332, 0.134897] | 0.078081 [0.048662, 0.110038] | 5000 | 20261230 |
| dev | fixed_typed_mask | recall_quasi | 127 | amo_deid | fixed_typed_mask | 0.758329 | 0.596049 | 0.16228 [0.135195, 0.191495] | 0.162071 [0.143085, 0.182036] | 5000 | 20261230 |
| dev | multi_op_no_audit | token_recall | 127 | amo_deid | multi_op_no_audit | 0.801287 | 0.693976 | 0.107311 [0.086514, 0.128886] | 0.098976 [0.085503, 0.112414] | 5000 | 20261230 |
| dev | multi_op_no_audit | mention_recall | 127 | amo_deid | multi_op_no_audit | 0.749504 | 0.606122 | 0.143382 [0.119165, 0.167793] | 0.143941 [0.126972, 0.160415] | 5000 | 20261230 |
| dev | multi_op_no_audit | token_precision | 127 | amo_deid | multi_op_no_audit | 0.64402 | 0.614022 | 0.029998 [0.021828, 0.038737] | 0.02898 [0.023302, 0.034814] | 5000 | 20261230 |
| dev | multi_op_no_audit | token_f1 | 127 | amo_deid | multi_op_no_audit | 0.714097 | 0.651555 | 0.062542 [0.049462, 0.076136] | 0.058011 [0.049163, 0.067124] | 5000 | 20261230 |
| dev | multi_op_no_audit | recall_direct | 127 | amo_deid | multi_op_no_audit | 0.954152 | 0.861592 | 0.092561 [0.053648, 0.132724] | 0.078081 [0.04903, 0.108358] | 5000 | 20261230 |
| dev | multi_op_no_audit | recall_quasi | 127 | amo_deid | multi_op_no_audit | 0.758329 | 0.596049 | 0.16228 [0.13433, 0.190687] | 0.162071 [0.142825, 0.181106] | 5000 | 20261230 |
| dev | single_op_pseudonymize | token_recall | 127 | amo_deid | single_op_pseudonymize | 0.801287 | 0.693976 | 0.107311 [0.086627, 0.129725] | 0.098976 [0.085587, 0.112766] | 5000 | 20261230 |
| dev | single_op_pseudonymize | mention_recall | 127 | amo_deid | single_op_pseudonymize | 0.749504 | 0.606122 | 0.143382 [0.119207, 0.16966] | 0.143941 [0.12707, 0.16114] | 5000 | 20261230 |
| dev | single_op_pseudonymize | token_precision | 127 | amo_deid | single_op_pseudonymize | 0.64402 | 0.614022 | 0.029998 [0.021916, 0.038996] | 0.02898 [0.023346, 0.035083] | 5000 | 20261230 |
| dev | single_op_pseudonymize | token_f1 | 127 | amo_deid | single_op_pseudonymize | 0.714097 | 0.651555 | 0.062542 [0.049754, 0.07668] | 0.058011 [0.049153, 0.067278] | 5000 | 20261230 |
| dev | single_op_pseudonymize | recall_direct | 127 | amo_deid | single_op_pseudonymize | 0.954152 | 0.861592 | 0.092561 [0.053945, 0.134832] | 0.078081 [0.049801, 0.109584] | 5000 | 20261230 |
| dev | single_op_pseudonymize | recall_quasi | 127 | amo_deid | single_op_pseudonymize | 0.758329 | 0.596049 | 0.16228 [0.134084, 0.192609] | 0.162071 [0.142274, 0.182311] | 5000 | 20261230 |
| test | amo_deid_no_safety_net | token_recall | 127 | amo_deid | amo_deid_no_safety_net | 0.794286 | 0.794286 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| test | amo_deid_no_safety_net | mention_recall | 127 | amo_deid | amo_deid_no_safety_net | 0.72972 | 0.72972 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| test | amo_deid_no_safety_net | token_precision | 127 | amo_deid | amo_deid_no_safety_net | 0.628487 | 0.628487 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| test | amo_deid_no_safety_net | token_f1 | 127 | amo_deid | amo_deid_no_safety_net | 0.701726 | 0.701726 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| test | amo_deid_no_safety_net | recall_direct | 127 | amo_deid | amo_deid_no_safety_net | 0.962835 | 0.962835 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| test | amo_deid_no_safety_net | recall_quasi | 127 | amo_deid | amo_deid_no_safety_net | 0.743355 | 0.743355 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5000 | 20261230 |
| test | fixed_delete | token_recall | 127 | amo_deid | fixed_delete | 0.794286 | 0.6912 | 0.103086 [0.085907, 0.121826] | 0.094655 [0.082651, 0.107319] | 5000 | 20261230 |
| test | fixed_delete | mention_recall | 127 | amo_deid | fixed_delete | 0.72972 | 0.582896 | 0.146824 [0.123927, 0.172392] | 0.14398 [0.127159, 0.161813] | 5000 | 20261230 |
| test | fixed_delete | token_precision | 127 | amo_deid | fixed_delete | 0.628487 | 0.599194 | 0.029294 [0.022928, 0.036843] | 0.026313 [0.020641, 0.032449] | 5000 | 20261230 |
| test | fixed_delete | token_f1 | 127 | amo_deid | fixed_delete | 0.701726 | 0.641917 | 0.05981 [0.049902, 0.07099] | 0.053595 [0.045976, 0.061852] | 5000 | 20261230 |
| test | fixed_delete | recall_direct | 127 | amo_deid | fixed_delete | 0.962835 | 0.884183 | 0.078652 [0.043292, 0.117704] | 0.073251 [0.044296, 0.103906] | 5000 | 20261230 |
| test | fixed_delete | recall_quasi | 127 | amo_deid | fixed_delete | 0.743355 | 0.572095 | 0.17126 [0.142323, 0.203756] | 0.163085 [0.142734, 0.185048] | 5000 | 20261230 |
| test | fixed_typed_mask | token_recall | 127 | amo_deid | fixed_typed_mask | 0.794286 | 0.6912 | 0.103086 [0.08636, 0.120943] | 0.094655 [0.082856, 0.106922] | 5000 | 20261230 |
| test | fixed_typed_mask | mention_recall | 127 | amo_deid | fixed_typed_mask | 0.72972 | 0.582896 | 0.146824 [0.123938, 0.171672] | 0.14398 [0.127366, 0.161804] | 5000 | 20261230 |
| test | fixed_typed_mask | token_precision | 127 | amo_deid | fixed_typed_mask | 0.628487 | 0.599194 | 0.029294 [0.022793, 0.036656] | 0.026313 [0.020728, 0.032149] | 5000 | 20261230 |
| test | fixed_typed_mask | token_f1 | 127 | amo_deid | fixed_typed_mask | 0.701726 | 0.641917 | 0.05981 [0.049928, 0.070784] | 0.053595 [0.046181, 0.061439] | 5000 | 20261230 |
| test | fixed_typed_mask | recall_direct | 127 | amo_deid | fixed_typed_mask | 0.962835 | 0.884183 | 0.078652 [0.043435, 0.119784] | 0.073251 [0.043265, 0.105802] | 5000 | 20261230 |
| test | fixed_typed_mask | recall_quasi | 127 | amo_deid | fixed_typed_mask | 0.743355 | 0.572095 | 0.17126 [0.141748, 0.203218] | 0.163085 [0.142725, 0.183839] | 5000 | 20261230 |
| test | multi_op_no_audit | token_recall | 127 | amo_deid | multi_op_no_audit | 0.794286 | 0.6912 | 0.103086 [0.086369, 0.120761] | 0.094655 [0.082745, 0.106941] | 5000 | 20261230 |
| test | multi_op_no_audit | mention_recall | 127 | amo_deid | multi_op_no_audit | 0.72972 | 0.582896 | 0.146824 [0.12382, 0.171145] | 0.14398 [0.127047, 0.161182] | 5000 | 20261230 |
| test | multi_op_no_audit | token_precision | 127 | amo_deid | multi_op_no_audit | 0.628487 | 0.599194 | 0.029294 [0.022728, 0.036337] | 0.026313 [0.020453, 0.032239] | 5000 | 20261230 |
| test | multi_op_no_audit | token_f1 | 127 | amo_deid | multi_op_no_audit | 0.701726 | 0.641917 | 0.05981 [0.049723, 0.07054] | 0.053595 [0.045958, 0.061463] | 5000 | 20261230 |
| test | multi_op_no_audit | recall_direct | 127 | amo_deid | multi_op_no_audit | 0.962835 | 0.884183 | 0.078652 [0.042113, 0.118227] | 0.073251 [0.043674, 0.106014] | 5000 | 20261230 |
| test | multi_op_no_audit | recall_quasi | 127 | amo_deid | multi_op_no_audit | 0.743355 | 0.572095 | 0.17126 [0.142045, 0.202573] | 0.163085 [0.142695, 0.184044] | 5000 | 20261230 |
| test | single_op_pseudonymize | token_recall | 127 | amo_deid | single_op_pseudonymize | 0.794286 | 0.6912 | 0.103086 [0.086329, 0.120875] | 0.094655 [0.083053, 0.107008] | 5000 | 20261230 |
| test | single_op_pseudonymize | mention_recall | 127 | amo_deid | single_op_pseudonymize | 0.72972 | 0.582896 | 0.146824 [0.124314, 0.171242] | 0.14398 [0.127552, 0.161275] | 5000 | 20261230 |
| test | single_op_pseudonymize | token_precision | 127 | amo_deid | single_op_pseudonymize | 0.628487 | 0.599904 | 0.028583 [0.021859, 0.035982] | 0.025182 [0.019212, 0.031287] | 5000 | 20261230 |
| test | single_op_pseudonymize | token_f1 | 127 | amo_deid | single_op_pseudonymize | 0.701726 | 0.642324 | 0.059402 [0.049383, 0.070308] | 0.052956 [0.045582, 0.060814] | 5000 | 20261230 |
| test | single_op_pseudonymize | recall_direct | 127 | amo_deid | single_op_pseudonymize | 0.962835 | 0.884183 | 0.078652 [0.043513, 0.117543] | 0.073251 [0.043929, 0.105261] | 5000 | 20261230 |
| test | single_op_pseudonymize | recall_quasi | 127 | amo_deid | single_op_pseudonymize | 0.743355 | 0.572095 | 0.17126 [0.142179, 0.202887] | 0.163085 [0.143145, 0.183987] | 5000 | 20261230 |

## Supplementary Note S3. Supplementary data files and code provenance

The complete TAB paired bootstrap rows in machine-readable form correspond to **Table S9** above; all estimates were generated from the frozen official per-document TAB metrics.

All synthetic clinical texts and ASQ-PHI texts sent to the external API were synthetic; no real patient records or private clinical data were sent. TAB texts sent to the API are public non-clinical ECHR judgments.

No API key, account token, or local sensitive configuration appears in the main article or this supplement.

Provenance layers are distinct: offline unit tests; derived statistic recomputation; cached-response replay with no API calls; and new API regeneration (not performed in this revision).
