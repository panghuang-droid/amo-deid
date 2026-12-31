"""真实 NER / IE 工程验证：20 篇合成 dev 文档，不调用任何 API。

用法（必须用装了 torch 的独立环境执行）：
    .venv_ner\\Scripts\\python tools\\validate_ner_engineering.py --n-docs 20
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amo_deid.config import PolicyConfig  # noqa: E402
from amo_deid.ner_adapters import (ClinicalIEExtractor, NERDeidDetector,  # noqa: E402
                                   merge_spans)


def load_docs(path: str, split: str, n: int):
    docs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("split") == split:
                docs.append(doc)
            if len(docs) >= n:
                break
    return docs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/pre/pre_corpus_v3.jsonl")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--n-docs", type=int, default=20)
    parser.add_argument("--deid-model", default="models/obi__deid_roberta_i2b2")
    parser.add_argument("--ie-model", default="models/d4data__biomedical-ner-all")
    parser.add_argument("--out", default="analysis/ner_engineering")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    docs = load_docs(args.corpus, args.split, args.n_docs)
    if not docs:
        raise SystemExit("没有可用文档")

    config = PolicyConfig()
    detector = NERDeidDetector(args.deid_model)
    extractor = ClinicalIEExtractor(args.ie_model)

    deid_stats = {"docs": 0, "entities": 0, "bad_offsets": [],
                  "unknown_types": [], "cross_type_overlaps": [],
                  "types": {}, "latency_ms": []}
    ie_stats = {"docs": 0, "entities": 0, "categories": {},
                "recall_hits": 0, "gold_terms": 0, "latency_ms": []}

    for doc in docs:
        text = doc["text"]
        started = time.time()
        detections = detector.detect(text)
        deid_stats["latency_ms"].append((time.time() - started) * 1000)
        deid_stats["docs"] += 1
        deid_stats["entities"] += len(detections)
        for det in detections:
            if text[det.start:det.end] != det.text:
                deid_stats["bad_offsets"].append(
                    {"doc_id": doc["doc_id"], "type": det.type,
                     "text": det.text})
            if config.risk_class_of(det.type) == "unknown":
                deid_stats["unknown_types"].append(det.type)
            deid_stats["types"][det.type] = deid_stats["types"].get(det.type, 0) + 1
        for first, second in zip(detections, detections[1:]):
            if (first.type != second.type and first.start < second.end
                    and first.end > second.start):
                deid_stats["cross_type_overlaps"].append(
                    {"doc_id": doc["doc_id"],
                     "pair": [first.type, second.type]})

        started = time.time()
        entities = extractor.extract(text)
        ie_stats["latency_ms"].append((time.time() - started) * 1000)
        ie_stats["docs"] += 1
        ie_stats["entities"] += len(entities)
        for item in entities:
            if text[item["start"]:item["end"]] != item["text"]:
                deid_stats["bad_offsets"].append(
                    {"doc_id": doc["doc_id"], "type": "IE:",
                     "text": item["text"]})
            ie_stats["categories"][item["type"]] = ie_stats["categories"].get(
                item["type"], 0) + 1
        surfaces = {item["text"].strip().lower() for item in entities}
        for term in doc.get("clinical_terms", []):
            ie_stats["gold_terms"] += 1
            surface = (term.get("text") or term.get("term") or "").strip().lower()
            if surface and surface in surfaces:
                ie_stats["recall_hits"] += 1

    # 长文本切分验证：强制小窗口，确认多窗合并后偏移仍然有效
    long_doc = max(docs, key=lambda d: len(d["text"]))
    small = NERDeidDetector(args.deid_model, window=32, stride=16)
    small_detections = small.detect(long_doc["text"])
    chunk_check = {
        "doc_id": long_doc["doc_id"], "chars": len(long_doc["text"]),
        "detections": len(small_detections),
        "bad_offsets": [d.text for d in small_detections
                        if long_doc["text"][d.start:d.end] != d.text],
        "merged_ok": all(
            long_doc["text"][s["start"]:s["end"]]
            for s in merge_spans(
                [{"start": d.start, "end": d.end, "type": d.type,
                  "score": d.confidence} for d in small_detections],
                text_length=len(long_doc["text"]))),
    }

    summary = {
        "deid": {
            "docs": deid_stats["docs"],
            "entities": deid_stats["entities"],
            "bad_offsets": deid_stats["bad_offsets"],
            "unknown_types": sorted(set(deid_stats["unknown_types"])),
            "cross_type_overlaps": deid_stats["cross_type_overlaps"][:10],
            "types": deid_stats["types"],
            "latency_mean_ms": round(statistics.mean(deid_stats["latency_ms"]), 1),
            "latency_max_ms": round(max(deid_stats["latency_ms"]), 1),
        },
        "ie": {
            "docs": ie_stats["docs"],
            "entities": ie_stats["entities"],
            "categories": ie_stats["categories"],
            "surface_recall": (round(ie_stats["recall_hits"]
                                     / ie_stats["gold_terms"], 3)
                               if ie_stats["gold_terms"] else None),
            "gold_terms": ie_stats["gold_terms"],
            "latency_mean_ms": round(statistics.mean(ie_stats["latency_ms"]), 1),
            "latency_max_ms": round(max(ie_stats["latency_ms"]), 1),
        },
        "chunk_check": chunk_check,
        "models": {"deid": args.deid_model, "ie": args.ie_model},
    }
    with open(os.path.join(args.out, "engineering_validation.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    failures = (summary["deid"]["bad_offsets"]
                or summary["deid"]["unknown_types"]
                or summary["chunk_check"]["bad_offsets"])
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
