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
