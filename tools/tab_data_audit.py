"""生成 TAB 下载 manifest 与字段完整性/统计报告（只读原始数据）。

输出：
- data/TAB/MANIFEST.json：官方 LICENSE 位置/哈希、下载日期、仓库 commit、
  数据文件 SHA256 与大小、版本信息。
- analysis/tab_data_audit.json / analysis/tab_data_audit.md：字段核查与统计。
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid.tab_loader import (TAB_REPO_COMMIT, TAB_VERSION,  # noqa: E402
                                 load_tab, summarize, validate_tab_file)

DEFAULT_REPO_DIR = os.path.join("data", "TAB_repo")
DEFAULT_TAB_DIR = os.path.join("data", "TAB")
DEFAULT_REPORT_BASE = os.path.join("analysis", "tab_data_audit")
TRACKED_FILES = [
    "echr_train.json", "echr_dev.json", "echr_test.json",
    "LICENSE.txt", "evaluation.py", "guidelines.md", "README.md",
]


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info(repo_dir: str) -> Dict[str, Any]:
    def run(args: List[str]) -> str:
        try:
            output = subprocess.check_output(
                ["git", "-C", repo_dir] + args, stderr=subprocess.STDOUT)
            return output.decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    commit = run(["rev-parse", "HEAD"])
    commit_meta = run(["log", "-1", "--format=%H|%ci|%s"])
    describe = run(["describe", "--tags", "--always"])
    remote = run(["remote", "get-url", "origin"])
    return {
        "commit": commit or TAB_REPO_COMMIT,
        "commit_metadata": commit_meta,
        "describe": describe,
        "remote_url": remote or (
            "https://github.com/NorskRegnesentral/"
            "text-anonymization-benchmark.git"),
    }


def build_manifest(repo_dir: str, tab_dir: str) -> Dict[str, Any]:
    license_repo_path = os.path.join(repo_dir, "LICENSE.txt")
    license_copy_path = os.path.join(tab_dir, "LICENSE.txt")
    if not os.path.exists(license_repo_path):
        raise FileNotFoundError("未找到官方 LICENSE：{}".format(license_repo_path))
    if not os.path.exists(license_copy_path):
        raise FileNotFoundError("未找到 LICENSE 副本：{}".format(license_copy_path))
    license_hash = sha256_file(license_repo_path)
    copy_hash = sha256_file(license_copy_path)
    if license_hash != copy_hash:
        raise ValueError("data/TAB/LICENSE.txt 与官方 LICENSE.txt 哈希不一致")
    license_text = open(license_repo_path, "r", encoding="utf-8").read()
    license_copyright = ""
    for line in license_text.splitlines():
        if line.strip().startswith("Copyright"):
            license_copyright = line.strip()
            break
    mtime = os.path.getmtime(license_repo_path)
    downloaded_at = datetime.datetime.fromtimestamp(mtime).astimezone().isoformat(
        timespec="seconds")
    download_date = downloaded_at[:10]
    files: Dict[str, Any] = {}
    for name in TRACKED_FILES:
        path = os.path.join(repo_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError("TAB 文件缺失：{}".format(path))
        files[name] = {
            "size_bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
        }
    return {
        "dataset": "TAB (Text Anonymization Benchmark)",
        "version": TAB_VERSION,
        "source_repo": "NorskRegnesentral/text-anonymization-benchmark",
        "license": {
            "id": "MIT",
            "copyright": license_copyright,
            "repo_file": "LICENSE.txt",
            "repo_sha256": license_hash,
            "saved_copy": os.path.join(tab_dir, "LICENSE.txt").replace("\\", "/"),
            "saved_copy_sha256": copy_hash,
            "readme_statement": "TAB is released under an MIT License.",
        },
        "download": {
            "download_date_local": download_date,
            "downloaded_at_local": downloaded_at,
            "method": "git clone --depth 1",
            "repo_dir": repo_dir.replace("\\", "/"),
            "git": git_info(repo_dir),
        },
        "files": files,
        "notes": [
            "原始文件只读保存于 data/TAB_repo/，未做任何修改。",
            "data/TAB/LICENSE.txt 为官方 LICENSE.txt 的逐字节副本。",
            "数据 split：train=1014、dev=127、test=127，共 1268 篇。",
            "ASQ-PHI 与 TAB 都未用于训练、调参或提示词优化；TAB 仅作外部迁移验证。",
        ],
    }


def collect_audit(repo_dir: str) -> Dict[str, Any]:
    splits = {}
    validations = {}
    all_docs = []
    for split in ("train", "dev", "test"):
        path = os.path.join(repo_dir, "echr_{}.json".format(split))
        validations[split] = validate_tab_file(path)
        docs = load_tab(path)
        all_docs.extend(docs)
        # 释放当前 split 的文档对象前先记录（all_docs 仍持有引用）
        splits[split] = path
    summary = summarize(all_docs)
    return {
        "validations": validations,
        "summary": summary,
    }


def _fmt(value: float, digits: int = 1) -> str:
    return ("{:.%df}" % digits).format(value)


def write_markdown(manifest: Dict[str, Any], audit: Dict[str, Any],
                   out_path: str) -> None:
    summary = audit["summary"]
    by_split = summary["by_split"]
    lines: List[str] = []
    lines.append("# TAB 本地下载、字段核查与数据统计（自动生成）")
    lines.append("")
    lines.append("- 生成方式：`python tools/tab_data_audit.py`（只读原始 JSON）")
    lines.append("- 数据集：{} ({})".format(
        manifest["dataset"], manifest["version"]))
    lines.append("- 来源仓库：`{}`".format(manifest["source_repo"]))
    lines.append("- commit：`{}`（{}）".format(
        manifest["download"]["git"]["commit"],
        manifest["download"]["git"]["commit_metadata"]))
    lines.append("- 下载日期（本地时区）：{}（{}）".format(
        manifest["download"]["download_date_local"],
        manifest["download"]["downloaded_at_local"]))
    lines.append("- 许可证：{}；{}；官方 LICENSE SHA256 `{}`".format(
        manifest["license"]["id"], manifest["license"]["copyright"],
        manifest["license"]["repo_sha256"]))
    lines.append("- 官方 LICENSE 副本：`{}`".format(
        manifest["license"]["saved_copy"]))
    lines.append("")
    lines.append("## 1. 文件哈希与版本")
    lines.append("")
    lines.append("| 文件 | 字节数 | SHA256 |")
    lines.append("|---|---:|---|")
    for name, meta in manifest["files"].items():
        lines.append("| {} | {} | `{}` |".format(
            name, meta["size_bytes"], meta["sha256"]))
    lines.append("")
    lines.append("## 2. 字段完整性核查")
    lines.append("")
    lines.append("| split | 文档 | annotator 条目 | 多 annotator 文档 | mention 数 | 字段/偏移问题数 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split in ("train", "dev", "test"):
        v = audit["validations"][split]
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            split, v["n_docs"], v["doc_annotator_entries"],
            v["multi_annotator_docs"], v["n_mentions"],
            sum(v["problems"].values())))
    lines.append("")
    total_problems = sum(
        sum(v["problems"].values()) for v in audit["validations"].values())
    lines.append("- 全部 mention 的 `text[start:end] == span_text`、偏移范围、"
                 "`identifier_type ∈ {{DIRECT, QUASI, NO_MASK}}`、mention_id "
                 "唯一性检查问题总数：**{}**。".format(total_problems))
    lines.append("- `task` 中需保护人员与 `meta.applicant` 不一致文档数：{}。".format(
        summary["protected_person_task_meta_mismatch"]))
    lines.append("- 含共指关系（`related_mentions`）的 mention 数：{}；"
                 "共指边数：{}。".format(
                     summary["mentions_with_related_mentions"],
                     summary["coreference_edges"]))
    lines.append("- 所有 mention 的 `entity_id`、`confidential_status`、"
                 "`edit_type` 与 `related_mentions` 均原样保留在加载输出中。")
    lines.append("")
    lines.append("## 3. 文档长度与规模（按 split）")
    lines.append("")
    lines.append("| split | 文档 | annotator 条目 | 多 annotator 文档 | mention 数 | 字符 mean | 字符 median | 字符 min | 字符 max | 字符 p90 | 词 mean | 词 median | 词 max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("train", "dev", "test"):
        s = by_split[split]
        lc = s["length_chars"]
        lw = s["length_words"]
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                split, s["n_docs"], s["annotator_entries"],
                s["multi_annotator_docs"], s["mentions"],
                _fmt(lc["mean"]), _fmt(lc["median"]), int(lc["min"]),
                int(lc["max"]), _fmt(lc["p90"]), _fmt(lw["mean"]),
                _fmt(lw["median"]), int(lw["max"])))
    lines.append("")
    lines.append("## 4. 实体类型分布（mention 计数）")
    lines.append("")
    entity_types = sorted(summary["entity_type_counts"].keys())
    header = "| entity_type | " + " | ".join(("train", "dev", "test", "合计")) + " |"
    lines.append(header)
    lines.append("|---|" + "---:|" * 4)
    for entity_type in entity_types:
        row = [entity_type]
        for split in ("train", "dev", "test"):
            row.append(str(by_split[split]["entity_type_counts"].get(
                entity_type, 0)))
        row.append(str(summary["entity_type_counts"][entity_type]))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## 5. 掩码类别（identifier_type）数量")
    lines.append("")
    lines.append("| split | DIRECT | QUASI | NO_MASK | 合计 |")
    lines.append("|---|---:|---:|---:|---:|")
    for split in ("train", "dev", "test"):
        c = by_split[split]["identifier_type_counts"]
        lines.append("| {} | {} | {} | {} | {} |".format(
            split, c.get("DIRECT", 0), c.get("QUASI", 0),
            c.get("NO_MASK", 0), sum(c.values())))
    lines.append("")
    lines.append("按语义类型 × identifier_type（全量）：")
    lines.append("")
    lines.append("| entity_type | DIRECT | QUASI | NO_MASK | 合计 |")
    lines.append("|---|---:|---:|---:|---:|")
    cross = summary["identifier_type_by_entity_type"]
    for entity_type in sorted(cross.keys()):
        c = cross[entity_type]
        lines.append("| {} | {} | {} | {} | {} |".format(
            entity_type, c.get("DIRECT", 0), c.get("QUASI", 0),
            c.get("NO_MASK", 0), sum(c.values())))
    lines.append("")
    lines.append("> 同一语义类型的 identifier_type 高度不一致（例如 PERSON 同时存在 "
                 "DIRECT/QUASI/NO_MASK；ORG 大部分为 NO_MASK），因此加载器逐 mention "
                 "保留原始 identifier_type，`mask_required` 只由该字段决定。")
    lines.append("")
    lines.append("## 6. 内部类型映射与 DEM 子类")
    lines.append("")
    lines.append("| 映射后内部类型 | mention 数 |")
    lines.append("|---|---:|")
    for key, value in sorted(
            summary["mapped_internal_type_counts"].items(),
            key=lambda item: (-item[1], item[0])):
        lines.append("| {} | {} |".format(key, value))
    lines.append("")
    lines.append("DEM 子类分布：")
    lines.append("")
    lines.append("| dem_subtype | mention 数 |")
    lines.append("|---|---:|")
    for key, value in sorted(
            summary["dem_subtype_counts"].items(),
            key=lambda item: (-item[1], item[0])):
        lines.append("| {} | {} |".format(key, value))
    lines.append("")
    lines.append("- `ORG` 仅映射为通用 `ORGANIZATION`，未使用 `HOSPITAL`。")
    lines.append("- `DEM` 按子类映射：仅年龄子类→AGE、职业/教育子类→OCCUPATION、"
                 "其余→DEMOGRAPHIC；不是统一映射。")
    lines.append("")
    lines.append("## 7. 未映射类型（显式保留，不静默丢弃）")
    lines.append("")
    lines.append("| 原始类型 | mention 数 | DIRECT | QUASI | NO_MASK |")
    lines.append("|---|---:|---:|---:|---:|")
    unmapped = summary["unmapped_types"]
    unmapped_by_id = summary["unmapped_by_identifier_type"]
    for raw_type in sorted(unmapped.keys()):
        c = unmapped_by_id.get(raw_type, {})
        lines.append("| {} | {} | {} | {} | {} |".format(
            raw_type, unmapped[raw_type], c.get("DIRECT", 0),
            c.get("QUASI", 0), c.get("NO_MASK", 0)))
    lines.append("")
    lines.append("## 8. 机密属性、编辑类型与质检")
    lines.append("")
    lines.append("| 字段 | 计数 |")
    lines.append("|---|---:|")
    for key in sorted(summary["confidential_status_counts"].keys()):
        lines.append("| confidential_status={} | {} |".format(
            key, summary["confidential_status_counts"][key]))
    for key in sorted(summary["edit_type_counts"].keys()):
        lines.append("| edit_type={} | {} |".format(
            key, summary["edit_type_counts"][key]))
    lines.append("| quality_checked=True | {} |".format(
        summary["quality_checked_true"]))
    lines.append("| quality_checked=False | {} |".format(
        summary["quality_checked_false"]))
    lines.append("")
    lines.append("## 9. 数据使用边界")
    lines.append("")
    lines.append("- TAB 仅用于非临床敏感文本外部迁移验证；未用于训练、调参、"
                 "提示词优化或阈值选择。")
    lines.append("- 50 篇冒烟样本从 dev 划分固定种子抽取并冻结（见 "
                 "`configs/tab_smoke50_dev.json`）；test 划分保持未触碰。")
    lines.append("- 本文件不含任何原始敏感文本内容；原始 TAB 文本只保存在本地 "
                 "`data/TAB_repo/`。")
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="TAB manifest + 字段核查")
    parser.add_argument("--repo", default=DEFAULT_REPO_DIR)
    parser.add_argument("--tab-dir", default=DEFAULT_TAB_DIR)
    parser.add_argument("--report-base", default=DEFAULT_REPORT_BASE)
    args = parser.parse_args()

    manifest = build_manifest(args.repo, args.tab_dir)
    manifest_path = os.path.join(args.tab_dir, "MANIFEST.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    audit = collect_audit(args.repo)
    json_path = args.report_base + ".json"
    md_path = args.report_base + ".md"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    write_markdown(manifest, audit, md_path)
    print("manifest:", manifest_path)
    print("audit json:", json_path)
    print("audit md:", md_path)
    summary = audit["summary"]
    print("docs:", summary["n_docs"], "mentions:", summary["mentions"])
    print("problems:", sum(
        sum(v["problems"].values()) for v in audit["validations"].values()))


if __name__ == "__main__":
    main()
