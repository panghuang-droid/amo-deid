# Three Core Result Tables (keep definitions separate; no pooled overall metric)

The three tables below come from different datasets, detectors, evaluators, and privacy/utility endpoints. They must be cited separately and must not be summed or averaged into a single cross-dataset score. TAB full-task status remains incomplete (1266/1268 valid C/D pairs; 2 train truncation failures); TAB test is complete (127/127).

# Core Table 1: Self-built synthetic clinical corpus — real-NER frozen test (n=100 documents, 50 virtual-patient clusters)

Data: `pre-corpus-v3` test split; detector: real frozen NER `obi/deid_roberta_i2b2` (`ner-deid-obi-i2b2-v1@557152273204b0a2`) with 15% FP / 10% FN noise injection; config `amo-deid-config-0.2.2` / `audit-prompt-v4` / `llm-auditor-v3`; seed 7; L2; utility evaluated with frozen real IE model `models/ie_finetune_pre_v1` (strict token-aligned evaluator; raw undeidentified strict F1 = 0.6509). The endpoint `doc_hard_leak` and strict IE F1 are specific to this dataset and evaluator and are not pooled with ASQ-PHI or TAB.

| Method | n | doc_hard_leak (95% CI) | direct residual | quasi residual | Real IE strict F1 | Strict F1 Δ vs raw | Hard-negative altered | Accepted new spans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_typed_mask | 100 | 0.460 [0.366, 0.557] | 0.1135 | 0.3775 | 0.7044 | +0.0535 | 0.0733 | 0 |
| single_op_pseudonymize | 100 | 0.470 [0.375, 0.567] | 0.1175 | 0.4050 | 0.6117 | -0.0391 | 0.0733 | 0 |
| multi_op_no_audit | 100 | 0.470 [0.375, 0.567] | 0.1175 | 0.4050 | 0.6242 | -0.0267 | 0.0733 | 0 |
| amo_deid_no_safety_net | 100 | 0.140 [0.085, 0.221] | 0.0323 | 0.3108 | 0.6498 | -0.0010 | 0.0733 | 104 |
| amo_deid | 100 | 0.140 [0.085, 0.221] | 0.0323 | 0.3108 | 0.6498 | -0.0010 | 0.0733 | 104 |

Paired clustered bootstrap (vp_id clusters=50, B=5000, seed=7): AMO-DeID vs fixed_typed_mask `doc_hard_leak` difference −0.320 [−0.410, −0.230]; strict IE F1 difference −0.0546 [−0.0837, −0.0278]; AMO-DeID vs raw strict F1 −0.0010 [−0.0356, +0.0343] (CI includes 0). Thus privacy improves over fixed masking, but AMO-DeID does not outperform fixed masking on strict utility in this test; do not claim simultaneous privacy–utility improvement over all baselines.

AMO candidate audit: accepted 104 new spans = exact typed TP 52 + type-mismatch 7 + boundary extension 2 + self-referential false-new 36 + non-PHI false-new 7; covered 59 initial FN. Source: `analysis/paired/20261230T185606_test100_realner_frozen_api/candidates.csv`; utility: `analysis/utility/20261230T185606_test100_realner_frozen_api/utility.csv`.

Run cost: 110 API calls; 124,291 prompt / 112,034 completion tokens; CNY 0.348359 at frozen unit prices (not provider bill).

---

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

---

# Core Table 3: TAB test (n=127) — non-clinical external transfer

TAB (European Court of Human Rights judgments) test split; 127/127 test documents completed for all six methods; real spaCy/TAB official evaluation without shims. Config `amo-deid-config-0.2.3` / `audit-prompt-v5-compact-batched` / `llm-auditor-v4-compact-batched` / `audit-schema-v2-compact` / `audit-trace-v2-batched`; batch_size=40, max_tokens=4096, retries=1; L2; frozen detections. TAB is non-clinical external transfer, not clinical validation.

| Method | n | Token recall | Mention recall | Token precision | Token F1 | DIRECT recall | QUASI recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_typed_mask | 127 | 0.6912 | 0.5829 | 0.5992 | 0.6419 | 0.8842 | 0.5721 |
| fixed_delete | 127 | 0.6912 | 0.5829 | 0.5992 | 0.6419 | 0.8842 | 0.5721 |
| single_op_pseudonymize | 127 | 0.6912 | 0.5829 | 0.5999 | 0.6423 | 0.8842 | 0.5721 |
| multi_op_no_audit | 127 | 0.6912 | 0.5829 | 0.5992 | 0.6419 | 0.8842 | 0.5721 |
| amo_deid_no_safety_net | 127 | 0.7943 | 0.7297 | 0.6285 | 0.7017 | 0.9628 | 0.7434 |
| amo_deid | 127 | 0.7943 | 0.7297 | 0.6285 | 0.7017 | 0.9628 | 0.7434 |

Paired document-cluster bootstrap (B=5000, seed=20261230): AMO-DeID vs fixed_typed_mask token F1 +0.0598 [0.0499, 0.0708], DIRECT recall +0.0787 [0.0434, 0.1198], QUASI recall +0.1713 [0.1417, 0.2032]; AMO-DeID vs C (no safety net) all differences 0.0 [0.0, 0.0]. Full six-method test metrics are in this table; full paired differences are in `table_tab_paired_bootstrap_test_b5000.md`.

---
