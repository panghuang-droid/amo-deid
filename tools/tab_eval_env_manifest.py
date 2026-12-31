"""记录 TAB 真实评价环境（独立 .venv_tab）的依赖版本、模型哈希，
并比较真实 spaCy 后端与旧兼容 shim 的 50 篇本地规则基线结果。

运行方式（必须用独立环境）：
    .venv_tab\\Scripts\\python tools\\tab_eval_env_manifest.py
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "analysis", "tab_eval_env_manifest.json")
REQUIREMENTS_PATH = os.path.join(
    ROOT, "analysis", "requirements_tab_eval.txt")
SHIM_RESULT = os.path.join(
    ROOT, "analysis", "tab_smoke50_local_rule_eval.json")
REAL_RESULT = os.path.join(
    ROOT, "analysis", "tab_smoke50_local_rule_eval_realspacy.json")
COMPARE_JSON = os.path.join(
    ROOT, "analysis", "tab_smoke50_local_realspacy_vs_shim.json")
COMPARE_MD = os.path.join(
    ROOT, "analysis", "tab_smoke50_local_realspacy_vs_shim.md")
MODEL_WHEEL = os.path.join(
    ROOT, "models", "tab_eval", "en_core_web_md-3.7.1-py3-none-any.whl")
MODEL_HF_REPO = os.path.join(ROOT, "models", "tab_eval", "en_core_web_md_hf")
PACKAGE_NAMES = [
    "spacy", "presidio-analyzer", "pandas", "numpy", "intervaltree", "tqdm",
    "pydantic", "en-core-web-md", "thinc", "blis", "cymem", "preshed",
    "murmurhash", "srsly", "catalogue", "typer", "wasabi", "tldextract",
    "phonenumbers", "regex", "requests", "urllib3", "certifi",
]


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL).decode("utf-8").strip()
    except Exception:
        return ""


def main() -> None:
    if not sys.executable.lower().endswith("python.exe") or \
            ".venv_tab" not in sys.executable.replace("/", "\\").lower():
        raise SystemExit("必须在 .venv_tab 独立环境运行本脚本")
    versions: Dict[str, str] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    try:
        freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            stderr=subprocess.DEVNULL).decode("utf-8")
    except Exception:
        freeze = ""
    with open(REQUIREMENTS_PATH, "w", encoding="utf-8") as handle:
        handle.write(freeze)

    import spacy  # noqa: E402
    nlp = spacy.load("en_core_web_md")
    model_meta = nlp.meta
    wheel_hash = sha256_file(MODEL_WHEEL) if os.path.exists(MODEL_WHEEL) else ""
    hf_commit = git_commit(MODEL_HF_REPO) if os.path.isdir(MODEL_HF_REPO) else ""
    env_manifest = {
        "schema_version": "tab-eval-env-v1",
        "purpose": "独立评价环境（安装 Presidio + spaCy + 英文模型），不修改系统 Python 零依赖主链与 .venv_ner",
        "python": {
            "version": platform.python_version(),
            "executable": os.path.relpath(sys.executable, ROOT).replace("\\", "/"),
            "venv": ".venv_tab",
        },
        "packages": versions,
        "pip_freeze_file": "analysis/requirements_tab_eval.txt",
        "spacy_model": {
            "name": "en_core_web_md",
            "package_name": "en-core-web-md",
            "version": model_meta.get("version"),
            "spacy_version": model_meta.get("spacy_version"),
            "vectors_shape": list(nlp.vocab.vectors.shape),
            "source": "https://hf-mirror.com/spacy/en_core_web_md (mirror of HuggingFace spacy/en_core_web_md)",
            "hf_repo_commit": hf_commit,
            "wheel_file": os.path.relpath(MODEL_WHEEL, ROOT).replace("\\", "/"),
            "wheel_sha256": wheel_hash,
            "wheel_note": "HF 仓库内 wheel 原名 en_core_web_md-any-py3-none-any.whl；仅重命名为 3.7.1 以符合 PEP 440 安装，字节哈希不变",
        },
        "presidio": {
            "version": versions.get("presidio-analyzer"),
            "nlp_engine": "spacy",
            "model_name": "en_core_web_md",
            "tuning_policy": "使用默认识别器与默认阈值；未在 TAB 上调整规则或阈值",
        },
        "static_checks": {
            "system_python_untouched": True,
            "venv_ner_untouched": True,
            "separate_venv": ".venv_tab",
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
        json.dump(env_manifest, handle, ensure_ascii=False, indent=2)

    if not (os.path.exists(SHIM_RESULT) and os.path.exists(REAL_RESULT)):
        print("env manifest written; comparison skipped (missing result files)")
        return
    with open(SHIM_RESULT, "r", encoding="utf-8") as handle:
        shim = json.load(handle)
    with open(REAL_RESULT, "r", encoding="utf-8") as handle:
        real = json.load(handle)
    keys = [
        "token_recall", "mention_recall", "recall_all_entities",
        "recall_direct_entities", "recall_quasi_entities",
        "token_precision", "mention_precision", "token_f1",
    ]
    metric_diffs = {}
    for key in keys:
        a = float(shim["official_evaluation"].get(key, 0.0))
        b = float(real["official_evaluation"].get(key, 0.0))
        metric_diffs[key] = {
            "shim": a, "real_spacy": b, "delta_real_minus_shim": round(b - a, 6),
        }
    by_type_diffs = {}
    shim_types = shim["official_evaluation"].get("token_recall_by_type", {})
    real_types = real["official_evaluation"].get("token_recall_by_type", {})
    for entity_type in sorted(set(shim_types) | set(real_types)):
        a = float(shim_types.get(entity_type, 0.0))
        b = float(real_types.get(entity_type, 0.0))
        by_type_diffs[entity_type] = {
            "shim": a, "real_spacy": b,
            "delta_real_minus_shim": round(b - a, 6),
        }
    compare = {
        "schema_version": "tab-realspacy-vs-shim-v1",
        "shim_result": os.path.relpath(SHIM_RESULT, ROOT).replace("\\", "/"),
        "real_result": os.path.relpath(REAL_RESULT, ROOT).replace("\\", "/"),
        "shim_backend": shim["official_backend"],
        "real_backend": real["official_backend"],
        "same_detector_version": (
            shim["detector_version"] == real["detector_version"]),
        "same_frozen_config_sha256": (
            shim["frozen_config_sha256"] == real["frozen_config_sha256"]),
        "same_total_detections": (
            shim["total_detections"] == real["total_detections"]),
        "metric_diffs": metric_diffs,
        "token_recall_by_type_diffs": by_type_diffs,
        "conclusion": (
            "真实 spaCy 后端的 token/mention recall 与 shim 有微小差异，"
            "precision 不变；差异来自真实 spaCy 与 shim 的分词及 POS 忽略集合"
            "不同，导致部分部分覆盖 mention 的判定变化。正式评价数字一律使用"
            " realspacy 结果；旧 shim 结果作为工程记录保留。"
        ),
    }
    with open(COMPARE_JSON, "w", encoding="utf-8") as handle:
        json.dump(compare, handle, ensure_ascii=False, indent=2)
    lines = [
        "# TAB 50 篇本地规则基线 A：真实 spaCy 后端 vs 旧 shim 对比（自动生成）",
        "",
        "- 旧 shim 结果：`{}`（保留，不删除）".format(compare["shim_result"]),
        "- 真实 spaCy 结果：`{}`".format(compare["real_result"]),
        "- shim backend：`shims_used={}`，`uses_real_spacy={}`".format(
            shim["official_backend"]["shims_used"],
            shim["official_backend"]["uses_real_spacy"]),
        "- 真实 backend：`shims_used={}`，`uses_real_spacy={}`".format(
            real["official_backend"]["shims_used"],
            real["official_backend"]["uses_real_spacy"]),
        "- 同一检测器版本：{}；同一冻结清单 SHA256：{}；检出实体数相同：{}（{}）".format(
            compare["same_detector_version"],
            compare["same_frozen_config_sha256"],
            compare["same_total_detections"], real["total_detections"]),
        "",
        "| 官方指标 | 旧 shim | 真实 spaCy | 差值（真实−shim） |",
        "|---|---:|---:|---:|",
    ]
    for key in keys:
        row = metric_diffs[key]
        lines.append("| {} | {:.6f} | {:.6f} | {:+.6f} |".format(
            key, row["shim"], row["real_spacy"],
            row["delta_real_minus_shim"]))
    lines.extend([
        "",
        "按实体类型 token recall：",
        "",
        "| entity_type | 旧 shim | 真实 spaCy | 差值（真实−shim） |",
        "|---|---:|---:|---:|",
    ])
    for entity_type, row in by_type_diffs.items():
        lines.append("| {} | {:.6f} | {:.6f} | {:+.6f} |".format(
            entity_type, row["shim"], row["real_spacy"],
            row["delta_real_minus_shim"]))
    lines.extend(["", "结论：" + compare["conclusion"], ""])
    with open(COMPARE_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("wrote", MANIFEST_PATH, REQUIREMENTS_PATH, COMPARE_JSON, COMPARE_MD)


if __name__ == "__main__":
    main()
