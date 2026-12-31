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
