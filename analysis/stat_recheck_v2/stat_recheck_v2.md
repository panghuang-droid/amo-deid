# Offline statistical recheck v2

## Self-built real-NER test: primary cluster-level analysis and sensitivity analyses

**Primary privacy evidence:** vp_id cluster paired percentile bootstrap 95% CI (B=5000, seed=7, 50 clusters).

**Primary p-value when reported:** exact cluster-level sign-flip permutation test; permutation unit = vp_id cluster; test statistic = mean paired document difference (cluster-size-weighted mean of cluster-level means); two-sided p = P(|T*| >= |T_obs|); complete enumeration over 2^50 cluster sign assignments (seed not applicable).

| comparison | mean | 95% CI | cluster sign-flip raw p | cluster sign-flip Holm p | MC check (B=100000, seed=20261231) |
|---|---:|---|---:|---:|---|
| fixed_typed_mask | -0.320000 | [-0.410000, -0.230000] | 1/67108864 (1.490116e-08 (log10=-7.827)) | 2.235174e-08 (log10=-7.651) | 0 exceedances / 100000 reps; +1 p=9.9999e-06 |
| single_op_pseudonymize | -0.330000 | [-0.420000, -0.240000] | 1/134217728 (7.450581e-09 (log10=-8.128)) | 2.235174e-08 (log10=-7.651) | 0 exceedances / 100000 reps; +1 p=9.9999e-06 |
| multi_op_no_audit | -0.330000 | [-0.420000, -0.240000] | 1/134217728 (7.450581e-09 (log10=-8.128)) | 2.235174e-08 (log10=-7.651) | 0 exceedances / 100000 reps; +1 p=9.9999e-06 |

Cluster sign-flip Holm family: AMO-DeID vs fixed_typed_mask, single_op_pseudonymize, multi_op_no_audit; endpoint `doc_hard_leak`.

**Sensitivity only (not cluster-adjusted):** CI-derived SE + two-sided normal approximation; and ordinary unclustered document-level exact two-sided McNemar. Both ignore clustering of documents within vp_id.

| comparison | normal-approx raw p | normal-approx Holm p | unclustered McNemar raw p | unclustered McNemar Holm p |
|---|---:|---:|---:|---:|
| fixed_typed_mask | 3.194556e-12 (log10=-11.496) | 3.194556e-12 (log10=-11.496) | 4.656613e-10 (log10=-9.332) | 6.984919e-10 (log10=-9.156) |
| single_op_pseudonymize | 6.639134e-13 (log10=-12.178) | 1.991740e-12 (log10=-11.701) | 2.328306e-10 (log10=-9.633) | 6.984919e-10 (log10=-9.156) |
| multi_op_no_audit | 6.639134e-13 (log10=-12.178) | 1.991740e-12 (log10=-11.701) | 2.328306e-10 (log10=-9.633) | 6.984919e-10 (log10=-9.156) |

Normal-approx legacy-rounded Holm p: single_op_pseudonymize=1.991740e-12 (log10=-11.701), multi_op_no_audit=1.991740e-12 (log10=-11.701), fixed_typed_mask=3.194556e-12 (log10=-11.496)

## ASQ-PHI: exact McNemar (primary; independent documents)

b=755 improved, c=0 worsened in each of the three main comparisons.
Raw exact two-sided p = 2^-754 = 1.055318e-227 (log10=-226.977); Holm-adjusted (family of 3) = 3.165953e-227 (log10=-226.499).

## TAB test: descriptive paired CI only; finite-sample p bounds not reported

B=5000, seed=20261230. For zero exceedances on one side: one-sided add-one = 1/(B+1) = 0.000199960; doubled two-sided = 2/(B+1) = 0.000399920. TAB main text reports paired percentile 95% CIs only.

C/D remains at the floor 1.0 in the old two-sided formula; no p value is used as a confirmatory TAB claim.
