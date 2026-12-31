"""在自建 train split 上微调临床 IE 抽取器（CPU，仅本地）。

金标准 = 生成器 clinical_terms（category 字段），dev/test 不参与训练。
初始化权重用已下载的 DistilBERT token 分类模型，避免额外下载。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CATEGORY_MAP = {
    "condition": "CONDITION",
    "medication": "MEDICATION",
    "lab": "LAB",
    "symptom": "SYMPTOM",
    "procedure": "PROCEDURE",
    "vital": "VITAL",
}


def load_split(path: str, split: str):
    docs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("split") == split:
                docs.append(doc)
    return docs


def build_label_space(docs):
    categories = set()
    for doc in docs:
        for term in doc.get("clinical_terms", []):
            mapped = CATEGORY_MAP.get(term.get("category"))
            if mapped:
                categories.add(mapped)
    labels = ["O"]
    for category in sorted(categories):
        labels.extend(["B-" + category, "I-" + category])
    return labels


def encode(doc, tokenizer, label2id, max_len=256):
    text = doc["text"]
    encoding = tokenizer(text, return_offsets_mapping=True,
                         add_special_tokens=True, truncation=True,
                         max_length=max_len)
    offsets = encoding["offset_mapping"]
    labels = []
    for index, (start, end) in enumerate(offsets):
        if index == 0 or index == len(offsets) - 1:
            labels.append(-100)
            continue
        assigned = "O"
        for term in doc.get("clinical_terms", []):
            category = CATEGORY_MAP.get(term.get("category"))
            if not category:
                continue
            if start >= term["start"] and end <= term["end"]:
                assigned = ("B-" if start == term["start"] else "I-") + category
                break
        labels.append(label2id[assigned])
    encoding["labels"] = labels
    encoding.pop("offset_mapping")
    return encoding


class Dataset:
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features["input_ids"])

    def __getitem__(self, index):
        return {k: v[index] for k, v in self.features.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/pre/pre_corpus_v3.jsonl")
    parser.add_argument("--init-model", default="models/d4data__biomedical-ner-all")
    parser.add_argument("--out", default="models/ie_finetune_pre_v1")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=256)
    args = parser.parse_args()

    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification,
                              Trainer, TrainingArguments)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    train_docs = load_split(args.corpus, "train")
    labels = build_label_space(train_docs)
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    print("labels", labels, "train docs", len(train_docs))

    tokenizer = AutoTokenizer.from_pretrained(args.init_model,
                                             local_files_only=True)
    features = {"input_ids": [], "attention_mask": [], "labels": []}
    for doc in train_docs:
        item = encode(doc, tokenizer, label2id, args.max_len)
        features["input_ids"].append(item["input_ids"])
        features["attention_mask"].append(item["attention_mask"])
        features["labels"].append(item["labels"])

    model = AutoModelForTokenClassification.from_pretrained(
        args.init_model, num_labels=len(labels), id2label=id2label,
        label2id=label2id, ignore_mismatched_sizes=True,
        local_files_only=True)
    collator = DataCollatorForTokenClassification(tokenizer)
    training_args = TrainingArguments(
        output_dir=os.path.join(args.out, "_trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=20,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=training_args,
                      train_dataset=Dataset(features),
                      data_collator=collator)
    trainer.train()
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    with open(os.path.join(args.out, "training_meta.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"init_model": args.init_model, "labels": labels,
                   "train_docs": len(train_docs), "epochs": args.epochs,
                   "batch_size": args.batch_size, "lr": args.lr,
                   "max_len": args.max_len,
                   "split": "train only"}, handle, ensure_ascii=False,
                  indent=2)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
