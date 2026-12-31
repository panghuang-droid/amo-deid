# Licensing Scope

This file explains which license applies to each part of the AMO-DeID candidate package. The two project licenses are **not** a blanket license over third-party materials.

## 1. AMO-DeID software code — MIT License

The original AMO-DeID software code and software configuration authored for this project are licensed under the **MIT License** in [`LICENSE`](LICENSE):

- original Python source code in `amo_deid/`, `tools/`, and `tests/` (including the generator program code);
- original software configuration/schema/policy files in `configs/`;
- the original local ASQ-PHI conversion script at `third_party/ASQ_PHI/convert_asq_phi.py`.

Where synthetic template text or synthetic content is embedded inside a source file (for example, in `tools/generate_dev_corpus.py`), the surrounding software code is MIT-licensed, while the synthetic template text/content is covered by CC BY 4.0 as described below.

## 2. Self-built synthetic corpus, templates, and documentation — CC BY 4.0

The following original project materials are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**, whose complete official legal code is in [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt):

- the self-built fully synthetic corpus and its metadata: `data/pre/pre_corpus_v3.jsonl`, `data/pre/manifest_2.json`, `data/dev/dev_corpus.jsonl`, `data/dev/manifest.json`;
- the synthetic generation templates/content contained in `tools/generate_dev_corpus.py` (as distinct from the generator program code);
- project documentation: `README.md`, `LICENSING.md`, `CITATION.cff`;
- project result documentation and derived textual/tabular results: `paper/`, `analysis/`, and the synthetic derived records in `runs/`.

Attribution should credit **Donghai Xu, Di Wang, and Qing Liu**, the project name **AMO-DeID**, and the method name **Audit-guided Multi-Operator De-identification**, and indicate if changes were made. This is a source-availability and attribution license for the original project materials; it does not grant rights to third-party materials.

## 3. Third-party materials — their own terms apply

The MIT and CC BY 4.0 licenses above do **not** apply to third-party code, data, models, or documentation. In particular:

- **TAB**: `third_party/TAB/LICENSE.txt`, `third_party/TAB/MANIFEST.json`, and `data/TAB_repo/evaluation.py` are official TAB materials and remain under TAB's **MIT License** and attribution; the official license copy is retained at `third_party/TAB/LICENSE.txt`.
- **ASQ-PHI**: raw ASQ-PHI data and query text are **not included**. No ASQ-PHI license is asserted here; use of ASQ-PHI remains subject to its official source terms. The local conversion/quality-check script `third_party/ASQ_PHI/convert_asq_phi.py` is original project code under MIT; `third_party/ASQ_PHI/asq_phi_quality_report.json` is a local quality report, not raw ASQ-PHI data.
- **Third-party models and packages**: no model weights are included. The models referenced in the README (for example `obi/deid_roberta_i2b2`, `d4data/biomedical-ner-all`, and local IE checkpoints) and third-party Python packages remain subject to their own licenses; obtain them from their official sources and follow those terms.
- **TAB raw text**: raw ECHR texts are not included. Obtain them from the official TAB repository under its license.

## 4. Summary table

| Material in this candidate | License / status |
|---|---|
| Original AMO-DeID Python code, tests, tools, configs, local ASQ converter script | MIT (`LICENSE`) |
| Self-built synthetic corpus/dev fixture, synthetic templates/content, project docs, derived project results | CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`) |
| Official TAB files included (`third_party/TAB/*`, `data/TAB_repo/evaluation.py`) | TAB MIT License (see `third_party/TAB/LICENSE.txt`) |
| ASQ-PHI raw data/text | Not included; official terms apply |
| Model weights and third-party packages | Not included; their own licenses apply |
