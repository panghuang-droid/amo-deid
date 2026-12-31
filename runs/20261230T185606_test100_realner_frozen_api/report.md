# AMO-DeID 预实验报告

由 `tools/run_preexperiment.py` 依据真实运行结果自动生成。

## 实验轨道

- **轨道**: audit_augmented（审计增强轨道）
- **可宣称范围**: 所有方法共享同一初始冻结检测；仅启用审计的方法可提交新增候选；直接标识符误报纠正默认关闭，评价的是补检增强策略。

旧轨道/旧 run 的结果不得与本报告混合计算。

## 运行配置

- **run_id**: 20261230T185606_test100_realner_frozen_api
- **corpus**: data/pre/pre_corpus_v3.jsonl
- **split**: test
- **n_docs_requested**: 100
- **n_docs_completed**: 100
- **tier**: L2
- **seed**: 7
- **provider**: api
- **model**: deepseek-chat
- **replay_run**: -
- **frozen_source**: computed
- **methods**: ['fixed_typed_mask', 'single_op_pseudonymize', 'multi_op_no_audit', 'amo_deid_no_safety_net', 'amo_deid']
- **max_rounds**: 3
- **method_switch_matrix**: {'fixed_typed_mask': {}, 'single_op_pseudonymize': {}, 'multi_op_no_audit': {'direct_safety_net': False, 'quasi_safety_net': False}, 'amo_deid_no_safety_net': {'direct_safety_net': False, 'quasi_safety_net': False}, 'amo_deid': {'direct_safety_net': True, 'quasi_safety_net': True}}
- **sample_stratified**: False
- **track**: audit_augmented
- **track_label**: 审计增强轨道
- **track_claim**: 所有方法共享同一初始冻结检测；仅启用审计的方法可提交新增候选；直接标识符误报纠正默认关闭，评价的是补检增强策略。
- **track_switches**: {'allow_new_spans': True, 'allow_fp_correction': False}
- **corpus_version**: pre-corpus-v3
- **corpus_sha256**: 8c62d08ee5b91a8a24787b54857c20a0a4ea5e048ccad1948c082a3fc139fece
- **shared_audit_trace**: True
- **audit_trace_summary**: {'trace_version': 'audit-trace-v1', 'traces_written': 110, 'traces_reused': 110, 'traces_total': 110}
- **det_noise_fp**: 0.15
- **det_noise_fn**: 0.1
- **max_calls**: 300
- **max_cost_cny**: 1.0
- **config_version**: amo-deid-config-0.2.2
- **prompt_version**: audit-prompt-v4
- **detector_version**: ner-deid-obi-i2b2-v1@557152273204b0a2
- **auditor_version**: llm-auditor-v3
- **truncated**: False
- **stop_reason**: 

## 检测（含噪声注入）与金标准对比

P=0.455 R=0.432 F1=0.443（TP=337 FP=403 FN=443）

## 方法对比（文档级均值 ± 样本标准差）

| method | n | 高风险泄露率 (95%CI) | 检测内泄露 | 直接残留 | 准标识符残留 | IE F1 | 临床保留 | 困难负样本被改 | 不安全终态 | 调用/篇 | 拦截 | 错误率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| amo_deid | 100 | 0.140 (0.085-0.221) | 0.015±0.065 | 0.032±0.088 | 0.311±0.282 | 0.984±0.051 | 1.000±0.000 | 0.073±0.244 | 0 / 648（出现级残留 44） | 1.10 | 13 | 0.000 |
| amo_deid_no_safety_net | 100 | 0.140 (0.085-0.221) | 0.015±0.065 | 0.032±0.088 | 0.311±0.282 | 0.984±0.051 | 1.000±0.000 | 0.073±0.244 | 0 / 648（出现级残留 44） | 1.10 | 13 | 0.000 |
| fixed_typed_mask | 100 | 0.460 (0.366-0.557) | 0.022±0.072 | 0.114±0.146 | 0.378±0.309 | 0.984±0.051 | 1.000±0.000 | 0.073±0.244 | 1 / 648（出现级残留 48） | 0.00 | 1 | 0.000 |
| multi_op_no_audit | 100 | 0.470 (0.375-0.567) | 0.027±0.077 | 0.118±0.149 | 0.405±0.333 | 0.984±0.051 | 1.000±0.000 | 0.073±0.244 | 3 / 648（出现级残留 60） | 0.00 | 10 | 0.000 |
| single_op_pseudonymize | 100 | 0.470 (0.375-0.567) | 0.027±0.077 | 0.118±0.149 | 0.405±0.333 | 0.984±0.051 | 1.000±0.000 | 0.073±0.244 | 3 / 648（出现级残留 60） | 0.00 | 10 | 0.000 |

## 成本

- API 调用次数：110
- 输入 / 输出 token：124291 / 112034
- 累计费用（人民币）：0.3484
- 单篇平均费用：0.00348

## 与基线差值（点估计）

### AMO-DeID vs fixed_typed_mask

| metric | baseline | amo_deid | delta |
|---|---|---|---|
| doc_hard_leak_rate | 0.4600 | 0.1400 | -0.3200 |
| direct_residual_rate_mean | 0.1135 | 0.0323 | -0.0812 |
| quasi_residual_rate_mean | 0.3775 | 0.3108 | -0.0667 |
| ie_f1_mean | 0.9843 | 0.9843 | +0.0000 |
| clinical_term_recall_mean | 1.0000 | 1.0000 | +0.0000 |
| hard_negative_alteration_rate_mean | 0.0733 | 0.0733 | +0.0000 |
| llm_calls_mean | 0.0000 | 1.1000 | +1.1000 |

### AMO-DeID vs single_op_pseudonymize

| metric | baseline | amo_deid | delta |
|---|---|---|---|
| doc_hard_leak_rate | 0.4700 | 0.1400 | -0.3300 |
| direct_residual_rate_mean | 0.1175 | 0.0323 | -0.0852 |
| quasi_residual_rate_mean | 0.4050 | 0.3108 | -0.0942 |
| ie_f1_mean | 0.9843 | 0.9843 | +0.0000 |
| clinical_term_recall_mean | 1.0000 | 1.0000 | +0.0000 |
| hard_negative_alteration_rate_mean | 0.0733 | 0.0733 | +0.0000 |
| llm_calls_mean | 0.0000 | 1.1000 | +1.1000 |

### AMO-DeID vs multi_op_no_audit

| metric | baseline | amo_deid | delta |
|---|---|---|---|
| doc_hard_leak_rate | 0.4700 | 0.1400 | -0.3300 |
| direct_residual_rate_mean | 0.1175 | 0.0323 | -0.0852 |
| quasi_residual_rate_mean | 0.4050 | 0.3108 | -0.0942 |
| ie_f1_mean | 0.9843 | 0.9843 | +0.0000 |
| clinical_term_recall_mean | 1.0000 | 1.0000 | +0.0000 |
| hard_negative_alteration_rate_mean | 0.0733 | 0.0733 | +0.0000 |
| llm_calls_mean | 0.0000 | 1.1000 | +1.1000 |

## 机制能力检查（审计器能否产生增量）

| method | 新增候选 提出/接受 | 拒绝(invalid/overlap/dup/out_of_scope) | 误报纠正 | 高危keep被锁 | 无合法动作(not_released) |
|---|---|---|---|---|---|
| amo_deid | 178 / 104 | 0/74/0/0 | 0 | 0 | 0 |
| amo_deid_no_safety_net | 178 / 104 | 0/74/0/0 | 0 | 0 | 0 |
| fixed_typed_mask | 0 / 0 | 0/0/0/0 | 0 | 0 | 0 |
| multi_op_no_audit | 0 / 0 | 0/0/0/0 | 0 | 0 | 0 |
| single_op_pseudonymize | 0 / 0 | 0/0/0/0 | 0 | 0 | 0 |

检测误报共 403 个，按类型：{'ID_NUMBER': 152, 'DATE': 131, 'AGE': 42, 'GEOGRAPHIC_LOCATION': 24, 'NAME': 33, 'HOSPITAL': 9, 'EMAIL': 6, 'PHONE': 6}

## 共享审计轨迹（C/D 配对消融）

- 逐文档比较 C vs D 每轮审计响应哈希：100 篇中 100 篇完全一致
- 共享轨迹下 C/D 的唯一差异应为 direct_safety_net 与 quasi_safety_net。

## 非 PHI 片段覆盖（困难负样本 / 注入误检 / 临床要素）
| method | 困难负样本被改 | 注入误检被改 | 临床要素保留 |
|---|---|---|---|
| amo_deid | 0.073 | 0/0 | 1.000 |
| amo_deid_no_safety_net | 0.073 | 0/0 | 1.000 |
| fixed_typed_mask | 0.073 | 0/0 | 1.000 |
| multi_op_no_audit | 0.073 | 0/0 | 1.000 |
| single_op_pseudonymize | 0.073 | 0/0 | 1.000 |

说明：困难负样本来自金标准预定义片段；注入误检来自噪声模型（按文本正则确定性生成，非金标准）；两者不能互相替代。

## 误报纠正正确性

| method | 纠正次数 | 正确（确非金标准PHI） | 错误（其实是金标准PHI） | 错误示例 |
|---|---|---|---|---|
| amo_deid | 0 | 0 | 0 | - |
| amo_deid_no_safety_net | 0 | 0 | 0 | - |
| fixed_typed_mask | 0 | 0 | 0 | - |
| multi_op_no_audit | 0 | 0 | 0 | - |
| single_op_pseudonymize | 0 | 0 | 0 | - |

## 停止原因分布

- **fixed_typed_mask**: all_resolved=99, single_pass_done=1
- **single_op_pseudonymize**: all_resolved=90, single_pass_done=10
- **multi_op_no_audit**: all_resolved=90, single_pass_done=10
- **amo_deid_no_safety_net**: all_resolved=97, no_improvement=3
- **amo_deid**: all_resolved=97, no_improvement=3

## 分层次结果（困难样本 vs 普通样本）

| method | stratum | n | 泄露率 | 直接残留 | 准标识符 | IE F1 | 困难负样本被改 | 不安全 |
|---|---|---|---|---|---|---|---|---|
| fixed_typed_mask | discharge_summary | 4 | 0.750 | 0.182 | 0.438 | 1.000 | 0.250 | 0 |
| fixed_typed_mask | ed_note | 4 | 0.250 | 0.031 | 0.500 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_abbrev_conflict | 5 | 0.400 | 0.080 | 0.000 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_date_numeric | 9 | 0.444 | 0.111 | 0.000 | 1.000 | 0.148 | 0 |
| fixed_typed_mask | hard_homograph | 10 | 0.600 | 0.140 | 0.550 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_nested_id | 5 | 0.400 | 0.100 | 0.000 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_phi_in_clinical | 8 | 0.375 | 0.100 | 0.562 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_repeat_mention | 5 | 0.400 | 0.150 | 0.000 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_same_name | 3 | 0.333 | 0.067 | 0.000 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | hard_unicode_short | 5 | 0.400 | 0.067 | 0.500 | 0.800 | 0.000 | 0 |
| fixed_typed_mask | nursing_handoff | 5 | 0.400 | 0.171 | 1.000 | 1.000 | 0.200 | 0 |
| fixed_typed_mask | oncology_consult | 4 | 0.250 | 0.042 | 0.417 | 1.000 | 0.000 | 0 |
| fixed_typed_mask | progress_note | 4 | 0.500 | 0.083 | 0.500 | 0.964 | 0.250 | 0 |
| fixed_typed_mask | radiology_report | 5 | 0.600 | 0.167 | 0.000 | 0.971 | 0.000 | 1 |
| fixed_typed_mask | referral_letter | 6 | 0.333 | 0.083 | 0.389 | 1.000 | 0.167 | 0 |
| fixed_typed_mask | triage_note | 4 | 0.750 | 0.107 | 0.500 | 1.000 | 0.250 | 0 |
| fixed_typed_mask | tumor_board | 14 | 0.500 | 0.143 | 0.607 | 0.980 | 0.071 | 0 |
| single_op_pseudonymize | discharge_summary | 4 | 0.750 | 0.182 | 0.500 | 1.000 | 0.250 | 0 |
| single_op_pseudonymize | ed_note | 4 | 0.250 | 0.031 | 0.500 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | hard_abbrev_conflict | 5 | 0.400 | 0.080 | 0.000 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | hard_date_numeric | 9 | 0.444 | 0.111 | 0.000 | 1.000 | 0.148 | 0 |
| single_op_pseudonymize | hard_homograph | 10 | 0.700 | 0.180 | 0.550 | 1.000 | 0.000 | 2 |
| single_op_pseudonymize | hard_nested_id | 5 | 0.400 | 0.100 | 0.000 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | hard_phi_in_clinical | 8 | 0.375 | 0.100 | 0.625 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | hard_repeat_mention | 5 | 0.400 | 0.150 | 0.000 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | hard_same_name | 3 | 0.333 | 0.067 | 0.000 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | hard_unicode_short | 5 | 0.400 | 0.067 | 0.700 | 0.800 | 0.000 | 0 |
| single_op_pseudonymize | nursing_handoff | 5 | 0.400 | 0.171 | 1.000 | 1.000 | 0.200 | 0 |
| single_op_pseudonymize | oncology_consult | 4 | 0.250 | 0.042 | 0.583 | 1.000 | 0.000 | 0 |
| single_op_pseudonymize | progress_note | 4 | 0.500 | 0.083 | 0.500 | 0.964 | 0.250 | 0 |
| single_op_pseudonymize | radiology_report | 5 | 0.600 | 0.167 | 0.000 | 0.971 | 0.000 | 0 |
| single_op_pseudonymize | referral_letter | 6 | 0.333 | 0.083 | 0.444 | 1.000 | 0.167 | 0 |
| single_op_pseudonymize | triage_note | 4 | 0.750 | 0.107 | 0.500 | 1.000 | 0.250 | 1 |
| single_op_pseudonymize | tumor_board | 14 | 0.500 | 0.143 | 0.607 | 0.980 | 0.071 | 0 |
| multi_op_no_audit | discharge_summary | 4 | 0.750 | 0.182 | 0.500 | 1.000 | 0.250 | 0 |
| multi_op_no_audit | ed_note | 4 | 0.250 | 0.031 | 0.500 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | hard_abbrev_conflict | 5 | 0.400 | 0.080 | 0.000 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | hard_date_numeric | 9 | 0.444 | 0.111 | 0.000 | 1.000 | 0.148 | 0 |
| multi_op_no_audit | hard_homograph | 10 | 0.700 | 0.180 | 0.550 | 1.000 | 0.000 | 2 |
| multi_op_no_audit | hard_nested_id | 5 | 0.400 | 0.100 | 0.000 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | hard_phi_in_clinical | 8 | 0.375 | 0.100 | 0.625 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | hard_repeat_mention | 5 | 0.400 | 0.150 | 0.000 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | hard_same_name | 3 | 0.333 | 0.067 | 0.000 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | hard_unicode_short | 5 | 0.400 | 0.067 | 0.700 | 0.800 | 0.000 | 0 |
| multi_op_no_audit | nursing_handoff | 5 | 0.400 | 0.171 | 1.000 | 1.000 | 0.200 | 0 |
| multi_op_no_audit | oncology_consult | 4 | 0.250 | 0.042 | 0.583 | 1.000 | 0.000 | 0 |
| multi_op_no_audit | progress_note | 4 | 0.500 | 0.083 | 0.500 | 0.964 | 0.250 | 0 |
| multi_op_no_audit | radiology_report | 5 | 0.600 | 0.167 | 0.000 | 0.971 | 0.000 | 0 |
| multi_op_no_audit | referral_letter | 6 | 0.333 | 0.083 | 0.444 | 1.000 | 0.167 | 0 |
| multi_op_no_audit | triage_note | 4 | 0.750 | 0.107 | 0.500 | 1.000 | 0.250 | 1 |
| multi_op_no_audit | tumor_board | 14 | 0.500 | 0.143 | 0.607 | 0.980 | 0.071 | 0 |
| amo_deid_no_safety_net | discharge_summary | 4 | 0.250 | 0.023 | 0.312 | 1.000 | 0.250 | 0 |
| amo_deid_no_safety_net | ed_note | 4 | 0.250 | 0.031 | 0.500 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_abbrev_conflict | 5 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_date_numeric | 9 | 0.000 | 0.000 | 0.000 | 1.000 | 0.148 | 0 |
| amo_deid_no_safety_net | hard_homograph | 10 | 0.200 | 0.040 | 0.450 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_nested_id | 5 | 0.200 | 0.033 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_phi_in_clinical | 8 | 0.125 | 0.050 | 0.562 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_repeat_mention | 5 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_same_name | 3 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | hard_unicode_short | 5 | 0.000 | 0.000 | 0.300 | 0.800 | 0.000 | 0 |
| amo_deid_no_safety_net | nursing_handoff | 5 | 0.400 | 0.114 | 0.800 | 1.000 | 0.200 | 0 |
| amo_deid_no_safety_net | oncology_consult | 4 | 0.000 | 0.000 | 0.250 | 1.000 | 0.000 | 0 |
| amo_deid_no_safety_net | progress_note | 4 | 0.000 | 0.000 | 0.500 | 0.964 | 0.250 | 0 |
| amo_deid_no_safety_net | radiology_report | 5 | 0.200 | 0.033 | 0.000 | 0.971 | 0.000 | 0 |
| amo_deid_no_safety_net | referral_letter | 6 | 0.167 | 0.028 | 0.389 | 1.000 | 0.167 | 0 |
| amo_deid_no_safety_net | triage_note | 4 | 0.000 | 0.000 | 0.500 | 1.000 | 0.250 | 0 |
| amo_deid_no_safety_net | tumor_board | 14 | 0.286 | 0.082 | 0.429 | 0.980 | 0.071 | 0 |
| amo_deid | discharge_summary | 4 | 0.250 | 0.023 | 0.312 | 1.000 | 0.250 | 0 |
| amo_deid | ed_note | 4 | 0.250 | 0.031 | 0.500 | 1.000 | 0.000 | 0 |
| amo_deid | hard_abbrev_conflict | 5 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid | hard_date_numeric | 9 | 0.000 | 0.000 | 0.000 | 1.000 | 0.148 | 0 |
| amo_deid | hard_homograph | 10 | 0.200 | 0.040 | 0.450 | 1.000 | 0.000 | 0 |
| amo_deid | hard_nested_id | 5 | 0.200 | 0.033 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid | hard_phi_in_clinical | 8 | 0.125 | 0.050 | 0.562 | 1.000 | 0.000 | 0 |
| amo_deid | hard_repeat_mention | 5 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid | hard_same_name | 3 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| amo_deid | hard_unicode_short | 5 | 0.000 | 0.000 | 0.300 | 0.800 | 0.000 | 0 |
| amo_deid | nursing_handoff | 5 | 0.400 | 0.114 | 0.800 | 1.000 | 0.200 | 0 |
| amo_deid | oncology_consult | 4 | 0.000 | 0.000 | 0.250 | 1.000 | 0.000 | 0 |
| amo_deid | progress_note | 4 | 0.000 | 0.000 | 0.500 | 0.964 | 0.250 | 0 |
| amo_deid | radiology_report | 5 | 0.200 | 0.033 | 0.000 | 0.971 | 0.000 | 0 |
| amo_deid | referral_letter | 6 | 0.167 | 0.028 | 0.389 | 1.000 | 0.167 | 0 |
| amo_deid | triage_note | 4 | 0.000 | 0.000 | 0.500 | 1.000 | 0.250 | 0 |
| amo_deid | tumor_board | 14 | 0.286 | 0.082 | 0.429 | 0.980 | 0.071 | 0 |

## 效用指标分布

- **amo_deid**: IE F1 取值 3 种 [0.8, 0.8571, 1.0]；临床保留 1 种 [1.0]
- **amo_deid_no_safety_net**: IE F1 取值 3 种 [0.8, 0.8571, 1.0]；临床保留 1 种 [1.0]
- **fixed_typed_mask**: IE F1 取值 3 种 [0.8, 0.8571, 1.0]；临床保留 1 种 [1.0]
- **multi_op_no_audit**: IE F1 取值 3 种 [0.8, 0.8571, 1.0]；临床保留 1 种 [1.0]
- **single_op_pseudonymize**: IE F1 取值 3 种 [0.8, 0.8571, 1.0]；临床保留 1 种 [1.0]

> 注意：临床要素保留在全部样本上恒为同一值（amo_deid、amo_deid_no_safety_net、fixed_typed_mask、multi_op_no_audit、single_op_pseudonymize）。当前代理效用指标**无法区分方法**，不得表述为"完全保持效用"。

## 失败与异常样本（0 条）

- 无

## 解释边界

- 本结果为自建全合成数据，ASQ-PHI 保持冻结，未参与生成/调参/提示词优化。
- 检测器为词典型代理并注入 15% 误检 / 10% 漏检噪声，检测性能不作为研究结论。
- 下游效用为词典代理抽取器，非真实医学信息抽取模型。
- 若 provider=rule，审计器为规则替身，结果不能作为 H1/H3 证据。
