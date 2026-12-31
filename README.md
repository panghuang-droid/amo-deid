# AMO-DeID Public Candidate Package

**Public repository:** https://github.com/panghuang-droid/amo-deid  
**Release status:** initial public release on the `main` branch; no GitHub Release, version tag, release date, or archive DOI is created by this release.  
**Project:** AMO-DeID — Audit-guided Multi-Operator De-identification.  
**Project overview:** AMO-DeID is a modular research prototype for audit-guided, multi-operator de-identification of clinical text. It contains the prototype code, synthetic evaluation data, frozen self-built evaluation results, derived statistics/tables, and offline evaluation entry points used in the associated study. This package is a research artifact only: **it does not establish that AMO-DeID is clinically effective, and it is not a regulatory-compliance or legal-safety certification.**  
**Data and privacy boundary:** all self-built clinical corpora in this package are **fully synthetic** and contain **no real patient records** or private clinical data. ASQ-PHI and TAB raw texts are not included; only official access information, metadata, and locally permitted derived outputs are included.  
**Audit-trace status:** the full LLM audit trace is **not publicly released** in this candidate. The package includes only already-reviewed derived evaluation results, statistics, file fingerprints/result hashes, and evaluation/reproduction scripts.

## 1. What this package contains

- AMO-DeID source code (`amo_deid/`), including the schema, policy, guardrails, operator implementations, structured auditor prompt/logic, span handling, and evaluation metrics.
- Configuration, prompt-related source, schema, guardrail, and policy files: `configs/` and the corresponding modules in `amo_deid/` (`auditor.py`, `schema.py`, `guardrail.py`, `policy.py`, `ops.py`). Prompts are embedded in the source code rather than stored as separate prompt files.
- Unit tests (`tests/`) and evaluation/statistics/replay scripts (`tools/`).
- The frozen fully synthetic `pre-corpus-v3` corpus and its manifest (`data/pre/pre_corpus_v3.jsonl`, `data/pre/manifest_2.json`). The generator and template definitions are in `tools/generate_dev_corpus.py`.
- A small synthetic development fixture used by the existing integration test (`data/dev/dev_corpus.jsonl`, `data/dev/manifest.json`).
- Frozen results for the primary self-built real-NER test run (`runs/20261230T185606_test100_realner_frozen_api/`): frozen detections, full and public per-document records, summary, report, and configuration snapshot. **The full LLM audit trace is not publicly released** and is not included.
- Derived paired, utility, statistical recheck, and paper-table outputs (`analysis/` and `paper/`), including `paper/supplementary_material_final.md`.
- Official third-party access metadata for TAB (MIT license, manifest, and official `evaluation.py`) and the ASQ-PHI conversion/quality-check script plus quality report. Raw ASQ-PHI and TAB texts are not redistributed.
- Root licensing and citation files: `LICENSE` (MIT), `LICENSE-CC-BY-4.0.txt`, `LICENSING.md`, and `CITATION.cff`.

## 2. Directory structure

```text
LICENSE                    MIT License for original AMO-DeID software code
LICENSE-CC-BY-4.0.txt      Official CC BY 4.0 legal code for synthetic corpus/templates/docs
LICENSING.md               Scope mapping and third-party attribution
CITATION.cff               Citation metadata (repository URL included; no version, date, or DOI)
README.md                  This file
amo_deid/                  Core AMO-DeID Python modules
configs/                   L2 and TAB configuration/type-map JSON files
data/pre/                  Frozen pre-corpus-v3 JSONL and v3 manifest
data/dev/                  Small synthetic dev fixture and manifest
runs/                      Selected frozen self-built test100 real-NER run
analysis/paired/           Paired candidate/endpoint analysis for self-built test100
analysis/utility/          Derived utility evaluation for self-built test100
analysis/stat_recheck_v2/  Precomputed read-only statistical recheck outputs
analysis/asq1051/          Aggregate ASQ-PHI statistical output (no raw queries)
paper/                     Supplementary material and core result tables
third_party/TAB/           Official TAB manifest and MIT license (no raw text)
data/TAB_repo/evaluation.py Official TAB evaluation.py (MIT; no raw text)
third_party/ASQ_PHI/       ASQ-PHI conversion script and quality report (no raw text)
tests/                     Unit and integration tests (unittest)
tools/                     Corpus generation, evaluation, statistics, replay, occurrence-aware and partial-residual evaluation scripts
```

## 3. Environment

- Verified Python version for this workspace and the frozen analyses: **Python 3.8.7**.
- Core unit tests use the standard library `unittest` test runner. No API key is required for offline tests.
- Optional real-NER/IE adapters use `transformers`, `torch`, and `numpy` when local model weights are supplied. Model weights are not included in this package.
- The TAB official evaluation environment recorded in the frozen study used **spaCy 3.7.5** and `en_core_web_md` **3.7.1** in a separate Python 3.8.7 environment. The TAB raw corpus and virtual environment are not included.
- No external API calls are required for the offline checks listed below. Do not commit real credentials or `.env` files when using the API-related scripts.

## 4. Data preparation and third-party access

### 4.1 Self-built fully synthetic pre-corpus-v3

- File: `data/pre/pre_corpus_v3.jsonl`
- SHA256: `8c62d08ee5b91a8a24787b54857c20a0a4ea5e048ccad1948c082a3fc139fece`
- Metadata: `data/pre/manifest_2.json` (the v3 manifest; `corpus_version` is `pre-corpus-v3`).
- The corpus contains 500 **fully synthetic** documents (train 300, dev 100, test 100) from 250 synthetic virtual patients, with synthetic PHI annotations, hard negatives, and clinical terms. It contains **no real patient records or private clinical data**.
- The generator contains the template definitions and deterministic generation logic:

```bash
python tools/generate_dev_corpus.py --n 500 --seed 20261230 --hard-ratio 0.5 --out <new_output.jsonl>
```

The script refuses to overwrite an existing output file and writes manifest metadata next to the output. Using a new output path reproduces the frozen corpus SHA256 above.

The small fixture `data/dev/dev_corpus.jsonl` is a separate synthetic development corpus used by the existing integration test; it is not the primary 500-document `pre-corpus-v3` corpus.

### 4.2 ASQ-PHI (raw data not included)

ASQ-PHI is an independent synthetic clinical stress-test corpus. Raw query text is not redistributed here. Obtain it from the official source described in the associated publication:

- Weatherhead J, Golovko G, McCaffrey P. ASQ-PHI: An adversarial synthetic data benchmark for clinical de-identification and search utility. *Data in Brief*. 2026;65:112586. DOI: `10.1016/j.dib.2026.112586`.
- The local conversion/quality-check script is at `third_party/ASQ_PHI/convert_asq_phi.py` (expects `synthetic_clinical_queries.txt` alongside it and produces `asq_phi.jsonl`, `asq_phi_errors.jsonl`, and `asq_phi_quality_report.json`).
- The local quality report records 1,051 records (832 PHI-positive, 219 hard-negative) and 2,973 tags, with 0 malformed records and 0 unmatched tags.
- Do not redistribute ASQ-PHI raw text without confirming its redistribution terms. No ASQ-PHI license is asserted by this package; its official terms apply.

### 4.3 TAB (raw data not included)

TAB is a non-clinical legal benchmark used for external transfer evaluation. Raw ECHR texts are not redistributed here. Official source information:

- Repository: `https://github.com/NorskRegnesentral/text-anonymization-benchmark`
- Version: `tab-v1.0`
- Commit: `558e09e26d6b36f5f78440074e6a233946d98bd9`
- License: MIT (official license copy and file hashes are in `third_party/TAB/LICENSE.txt` and `third_party/TAB/MANIFEST.json`)
- The official evaluation script `evaluation.py` is included at `data/TAB_repo/evaluation.py` under the same MIT license; it contains no raw ECHR text.
- Expected files include `echr_train.json`, `echr_dev.json`, and `echr_test.json` with hashes recorded in the TAB manifest.
- TAB loading and type mapping code is in `amo_deid/tab_loader.py`, `amo_deid/tab_detector.py`, `amo_deid/tab_official_eval.py`, and `configs/tab_type_map_v1.json`.
- Do not redistribute TAB raw text without confirming its redistribution terms; the official repository and license should be used.

### 4.4 Third-party models

No model weights are included. The models referenced by the frozen study remain subject to their own licenses and should be obtained from their official sources/model cards:

- `obi/deid_roberta_i2b2` (base for the frozen real-NER detector; no weights included);
- `d4data/biomedical-ner-all` (initialization for the local IE model; no weights included);
- any local IE checkpoint (`models/ie_finetune_pre_v1` is referenced by identifier/fingerprint only; no weights included);
- optional third-party Python packages (`transformers`, `torch`, `numpy`, `spaCy`, etc.) installed separately under their own licenses.

## 5. Model and version identifiers

The frozen identifiers are:

| Component | Identifier / fingerprint | Source |
|---|---|---|
| Frozen real NER detector | `ner-deid-obi-i2b2-v1@557152273204b0a2`; base model `obi/deid_roberta_i2b2`; weight-file SHA-256 prefix `557152273204b0a2` | Primary run metadata and manuscript |
| Local IE model | `models/ie_finetune_pre_v1`; weight-file SHA-256 prefix `525d7d832be8dc16`; initialized from `d4data/biomedical-ner-all` and fine-tuned on the synthetic train split only | Manuscript |
| Main self-built/ASQ configuration | `amo-deid-config-0.2.2`; prompt `audit-prompt-v4`; auditor `llm-auditor-v3`; model API identifier `deepseek-chat` | Primary run metadata |
| TAB configuration | `amo-deid-config-0.2.3`; `audit-prompt-v5-compact-batched`; `llm-auditor-v4-compact-batched`; `tab-type-map-v1`; `tab-rule-detector-v1`; official TAB commit `558e09e26d6b36f5f78440074e6a233946d98bd9` | Manuscript and configurations |
| TAB evaluation environment | spaCy 3.7.5; `en_core_web_md` 3.7.1 (wheel SHA-256 `6a0f857a2b4d219c6fa17d455f82430b365bf53171a2d919b9376e5dc9be032e`) | Manuscript |

Provider-side model snapshots and invoice-level provider billing records were not available in the frozen study; costs are frozen-price estimates.

## 6. Offline evaluation and reproduction entry points (no API required)

Run commands from the candidate package root. Use a new output directory when a script creates runs.

### 6.1 Unit tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Tests that require ASQ-PHI or TAB raw files are skipped when those files are absent. Model-dependent adapter tests may require optional packages/weights. No API key is needed.

### 6.2 Minimal offline evaluation

```bash
python tools/run_minimal_eval.py --split dev --tier L2 --runs-dir <new_runs_dir> --run-name offline_check
```

This entry uses the deterministic rule detector and rule auditor and does **not** call an external API or require an API key. It reads `data/dev/dev_corpus.jsonl` by default and writes a new run directory. It is an offline smoke check, not a substitute for the frozen main experiment.

### 6.3 Frozen-result inspection and statistics

- Primary frozen run: `runs/20261230T185606_test100_realner_frozen_api/`
- Paired analysis: `analysis/paired/20261230T185606_test100_realner_frozen_api/`
- Derived utility outputs: `analysis/utility/20261230T185606_test100_realner_frozen_api_v2_loose/`
- Precomputed statistical recheck: `analysis/stat_recheck_v2/stat_recheck_v2.json` and `.md`
- Core tables: `paper/table_core_pretest_realner.{csv,md}`, `paper/table_core_asq_phi_1051.{csv,md}`, `paper/table_core_03_tab_test127.{csv,md}`, `paper/three_core_tables.md`
- `tools/stat_recheck_v2.py` is included for provenance, but a full run requires non-redistributed ASQ-PHI/TAB frozen inputs. A read-only partial recomputation from the included self-built frozen records is documented in the release validation report.

### 6.4 Utility, replay, and audit-trace limitations

- `tools/evaluate_utility.py` requires the local IE checkpoint weights, which are not included.
- `tools/offline_d_replay.py` requires TAB raw texts and full TAB audit traces, which are not included.
- **The full LLM audit trace for the self-built primary run is not publicly released in this candidate.** Do not claim that the full audit trajectory is publicly available. Only already-reviewed derived results, statistics, file fingerprints/result hashes, and evaluation/reproduction scripts are included.
- No API calls are needed or performed by the offline checks in this candidate.

### 6.5 Stale-entity safety and occurrence/partial-residual evaluation updates

- `amo_deid/pipeline.py` includes the reviewed stale-entity termination safeguard: when no pending in-scope entities remain, unresolved in-scope stale entities are checked before an `all_resolved` stop. An unresolved stale direct entity terminates as `controlled_failure` with `stop_reason=stale_direct_unresolved` and `quarantine=True`; a quasi-identifier-only stale state terminates as `stale_entity_unresolved` under the same quarantine accounting. Output text, status, and action trace are retained for review. The same stale terminal check runs after edits that leave no exposed in-scope entities and at loop exit. Across frozen logs stale=0, so this path was exercised only by offline tests and no frozen result was regenerated.
- Offline regression/characterization tests (no API key, no network):
  ```bash
  python tests/test_stale_safety.py
  python tests/test_occurrence_and_span_handling.py
  python -m unittest tests.test_partial_residual_eval
  python -m unittest discover -s tests -p "test_*.py"
  ```
- `tools/occurrence_aware_eval.py` is the reviewed occurrence-aware candidate-quality evaluation script; `tools/partial_residual_eval.py` is the reviewed document-set aggregation/evaluation script for partial residual occurrences. Both are offline and make no API calls. They are included for provenance; a full run requires non-redistributed ASQ-PHI/TAB inputs, corresponding frozen run artifacts, and cached replay/audit inputs that are not included in this repository. The public copy of `partial_residual_eval.py` omits generation of pending manual-review label CSVs; no human labels or unverified document-level review lists are redistributed.

## 7. Licensing, attribution, and publication status

### 7.1 Project license scope

- **AMO-DeID software code:** MIT License — see [`LICENSE`](LICENSE). This covers original Python source code in `amo_deid/`, `tools/`, and `tests/`, original software configuration in `configs/`, and the original local ASQ-PHI converter script. Generator program code is MIT; synthetic template text/content embedded in the generator is CC BY 4.0.
- **Self-built synthetic corpus, generation templates/content, and project documentation/results:** Creative Commons Attribution 4.0 International (CC BY 4.0) — see [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt). This covers `data/pre/`, `data/dev/`, synthetic template content, `README.md`, `LICENSING.md`, `CITATION.cff`, `paper/`, `analysis/`, and synthetic derived records in `runs/`.
- The complete scope mapping is in [`LICENSING.md`](LICENSING.md). **The AMO-DeID MIT and CC BY 4.0 licenses do not apply to third-party code, data, models, or documentation.**

### 7.2 Third-party attribution (not covered by AMO-DeID licenses)

- **TAB:** official TAB materials included in this candidate (`third_party/TAB/LICENSE.txt`, `third_party/TAB/MANIFEST.json`, and `data/TAB_repo/evaluation.py`) remain under TAB's MIT License and attribution; the official license copy is retained at `third_party/TAB/LICENSE.txt`. Raw TAB texts are not included.
- **ASQ-PHI:** raw ASQ-PHI text is not included and no ASQ-PHI license is asserted; its official terms apply. The local conversion script is project code under MIT; the local quality report is not raw ASQ-PHI data.
- **Models and packages:** no model weights or third-party package code are bundled; their own licenses apply. See Section 4.4.

### 7.3 Citation and publication status

- `CITATION.cff` records the confirmed authors (Donghai Xu, Di Wang, Qing Liu), project name AMO-DeID, method name Audit-guided Multi-Operator De-identification, software license MIT, and `repository-code: https://github.com/panghuang-droid/amo-deid`. It intentionally does **not** include a version number, release date, or DOI.
- Public repository: https://github.com/panghuang-droid/amo-deid. No version tag, GitHub Release, Zenodo/archive DOI, or release date is created by this initial release.
- The full audit trace is not publicly released. Zenodo/archive DOI decisions remain pending author confirmation.
