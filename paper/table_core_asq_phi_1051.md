# Core Table 2: ASQ-PHI independent clinical pressure test (n=1051)

Synthetic English clinical queries: 832 PHI-positive documents and 219 hard-negative documents; frozen independent test set, not used for training, prompt tuning, threshold or operator selection. Detector: rule detector v0 with 15% FP / 10% FN noise injection; detection P=0.504, R=0.353, F1=0.415 (descriptive only, not a research endpoint). Config `amo-deid-config-0.2.2` / `audit-prompt-v4` / `llm-auditor-v3`; seed 7; L2. Utility is a dictionary-proxy extractor and is not a real clinical IE model; it does not discriminate methods here and must not be reported as preserved clinical utility.

| Method | n | doc_hard_leak (95% CI) | direct residual | quasi residual | hard-negative altered | Dictionary-proxy IE F1 (non-discriminative) | New spans proposed / accepted / overlap-rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_typed_mask | 1051 | 0.7421 [0.7149, 0.7677] | 0.4041 | 0.3140 | 0.1465 | 0.7621 | 0 / 0 / 0 |
| single_op_pseudonymize | 1051 | 0.7421 [0.7149, 0.7677] | 0.4043 | 0.3140 | 0.1465 | 0.7621 | 0 / 0 / 0 |
| multi_op_no_audit | 1051 | 0.7421 [0.7149, 0.7677] | 0.4043 | 0.3140 | 0.1465 | 0.7621 | 0 / 0 / 0 |
| amo_deid_no_safety_net | 1051 | 0.0238 [0.0162, 0.0349] | 0.0170 | 0.0114 | 0.1465 | 0.7621 | 1774 / 1764 / 10 |
| amo_deid | 1051 | 0.0238 [0.0162, 0.0349] | 0.0170 | 0.0114 | 0.1465 | 0.7621 | 1774 / 1764 / 10 |

AMO-DeID vs fixed_typed_mask point differences: `doc_hard_leak` −0.7184, direct residual −0.3870, quasi residual −0.3026; hard-negative alteration difference 0.0000; dictionary-proxy IE F1 difference 0.0000 (non-discriminative). Paired difference CIs were not produced in the original frozen ASQ-PHI run and are not fabricated here; method-level 95% CIs for `doc_hard_leak` are reported in the table. Audit candidate accounting: 1,774 proposed, 1,764 accepted, 0 invalid, 10 overlap-rejected, 0 duplicate, 0 out-of-scope. Run cost: 976 calls; 850,191 prompt / 528,760 completion tokens; CNY 1.907711 at frozen unit prices (not provider bill).

Evaluation definitions are ASQ-PHI-specific and are not pooled with the real-NER test or TAB test.
