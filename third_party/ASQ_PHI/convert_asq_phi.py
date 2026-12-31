"""
ASQ-PHI 数据转换与质量检查脚本。

使用方法：
1. 将本脚本与 synthetic_clinical_queries.txt 放在同一目录。
2. 运行：python convert_asq_phi.py
3. 输出 asq_phi.jsonl、asq_phi_errors.jsonl 和 asq_phi_quality_report.json。

仅使用 Python 标准库，兼容 Python 3.8。
"""

import json
import re
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "synthetic_clinical_queries.txt"
OUTPUT = BASE_DIR / "asq_phi.jsonl"
ERROR_OUTPUT = BASE_DIR / "asq_phi_errors.jsonl"
REPORT_OUTPUT = BASE_DIR / "asq_phi_quality_report.json"


def load_tags(tag_part, record_id, errors, stats):
    """解析一条记录中的 PHI JSON 标签。"""
    tags = []

    for line_number, line in enumerate(tag_part.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        try:
            tag = json.loads(line)
            value = tag["value"]
            identifier_type = tag["identifier_type"]

            if not isinstance(value, str) or not value:
                raise ValueError("value must be a non-empty string")
            if not isinstance(identifier_type, str) or not identifier_type:
                raise ValueError("identifier_type must be a non-empty string")

            tags.append({
                "type": identifier_type,
                "text": value
            })
            stats["tags_total"] += 1

        except Exception as exc:
            stats["invalid_tag_lines"] += 1
            errors.append({
                "record_id": record_id,
                "line_number": line_number,
                "error": "invalid_JSON_tag",
                "message": str(exc),
                "raw_line": line
            })

    return tags


def find_matches(text, value):
    """
    在原始正文中查找敏感值。

    首先精确匹配；同时兼容直撇号 ' 与弯撇号 ’ 的差异。
    不修改原始正文，因此不会改变正文字符位置。
    """
    search_values = [value]

    if "'" in value:
        search_values.append(value.replace("'", "’"))

    if "’" in value:
        search_values.append(value.replace("’", "'"))

    matches = []

    # dict.fromkeys 用于去重，并保持搜索值顺序。
    for search_value in dict.fromkeys(search_values):
        matches.extend(
            re.finditer(re.escape(search_value), text)
        )

    matches.sort(key=lambda match: (match.start(), match.end()))
    return matches


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            "未找到输入文件：{}\n"
            "请确认 convert_asq_phi.py 与 synthetic_clinical_queries.txt "
            "位于同一目录。".format(INPUT)
        )

    raw = INPUT.read_text(encoding="utf-8-sig")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")

    records = []
    errors = []
    stats = Counter()

    blocks = raw.split("===QUERY===")[1:]

    for block_number, block in enumerate(blocks, start=1):
        record_id = "asq_{:04d}".format(block_number)

        if "===PHI_TAGS===" not in block:
            stats["malformed_records"] += 1
            errors.append({
                "record_id": record_id,
                "error": "missing_PHI_TAGS_marker",
                "raw_block": block
            })
            continue

        query_part, tag_part = block.split("===PHI_TAGS===", 1)
        text = query_part.strip("\n")

        if not text.strip():
            stats["malformed_records"] += 1
            errors.append({
                "record_id": record_id,
                "error": "empty_query",
                "raw_block": block
            })
            continue

        tags = load_tags(tag_part, record_id, errors, stats)
        entities = []
        used_spans = set()

        for tag in tags:
            value = tag["text"]
            matches = find_matches(text, value)

            if not matches:
                stats["unmatched_tags"] += 1
                errors.append({
                    "record_id": record_id,
                    "error": "PHI_value_not_found_in_query",
                    "tag": tag
                })
                continue

            # 同一个值出现多次时，优先分配尚未使用的位置。
            unused_matches = [
                match for match in matches
                if (match.start(), match.end()) not in used_spans
            ]

            if not unused_matches:
                stats["duplicate_or_conflicting_tags"] += 1
                errors.append({
                    "record_id": record_id,
                    "error": "duplicate_tag_or_no_unused_position",
                    "tag": tag
                })
                continue

            if len(matches) > 1:
                stats["ambiguous_tags_multiple_occurrences"] += 1

            match = unused_matches[0]
            start, end = match.start(), match.end()

            # 检查与其他实体是否存在交叉或包含关系。
            if any(
                start < entity["end"] and end > entity["start"]
                for entity in entities
            ):
                stats["overlapping_entities"] += 1
                errors.append({
                    "record_id": record_id,
                    "error": "overlapping_entity_span",
                    "tag": tag,
                    "start": start,
                    "end": end
                })

            # 实体文本直接取自原始正文，保证 text[start:end] 与实体一致。
            matched_text = text[start:end]
            entity = {
                "type": tag["type"],
                "text": matched_text,
                "start": start,
                "end": end
            }

            # 如果原始标签与正文存在撇号差异，保留标签以便追溯。
            if matched_text != value:
                entity["label_text"] = value
                entity["normalization"] = "apostrophe_compatibility_match"
                stats["apostrophe_normalized_matches"] += 1

            entities.append(entity)
            used_spans.add((start, end))
            stats["matched_tags"] += 1

        entities.sort(key=lambda entity: (entity["start"], entity["end"]))

        records.append({
            "id": record_id,
            "source": "ASQ-PHI",
            "text": text,
            "entities": entities,
            "is_hard_negative": len(tags) == 0
        })

    # 检查完全重复的查询文本。
    text_counts = Counter(record["text"] for record in records)
    duplicate_texts = {
        text: count for text, count in text_counts.items()
        if count > 1
    }

    report = {
        "record_count": len(records),
        "phi_positive_records": sum(
            not record["is_hard_negative"] for record in records
        ),
        "hard_negative_records": sum(
            record["is_hard_negative"] for record in records
        ),
        "tags_total": stats["tags_total"],
        "matched_tags": stats["matched_tags"],
        "unmatched_tags": stats["unmatched_tags"],
        "apostrophe_normalized_matches": stats[
            "apostrophe_normalized_matches"
        ],
        "malformed_records": stats["malformed_records"],
        "invalid_tag_lines": stats["invalid_tag_lines"],
        "duplicate_or_conflicting_tags": stats[
            "duplicate_or_conflicting_tags"
        ],
        "ambiguous_tags_multiple_occurrences": stats[
            "ambiguous_tags_multiple_occurrences"
        ],
        "overlapping_entities": stats["overlapping_entities"],
        "duplicate_query_texts": len(duplicate_texts),
        "offset_convention": "zero-based start; exclusive end"
    }

    with OUTPUT.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ERROR_OUTPUT.open("w", encoding="utf-8") as file:
        for error in errors:
            file.write(json.dumps(error, ensure_ascii=False) + "\n")

    REPORT_OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n转换后的数据：{}".format(OUTPUT))
    print("异常记录：{}".format(ERROR_OUTPUT))
    print("质量报告：{}".format(REPORT_OUTPUT))

    if errors:
        print(
            "\n注意：仍有 {} 条异常或待复核事项，"
            "请查看 asq_phi_errors.jsonl。".format(len(errors))
        )


if __name__ == "__main__":
    main()