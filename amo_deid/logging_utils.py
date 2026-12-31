"""运行日志：每次运行独立目录，避免静默覆盖历史结果。"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

from .schema import DocRunResult


def new_run_dir(base_dir: str, run_name: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    candidate = os.path.join(base_dir, "{}_{}".format(stamp, run_name))
    suffix = 0
    while os.path.exists(candidate):
        suffix += 1
        candidate = os.path.join(
            base_dir, "{}_{}_{}".format(stamp, run_name, suffix))
    os.makedirs(candidate, exist_ok=False)
    return candidate


def write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)


class RunLogger:
    """同时写完整记录（含文本）与公开记录（不含文本）。"""

    def __init__(self, run_dir: str, run_id: str,
                 store_text: bool = True) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.store_text = store_text
        self.records = 0
        self._full_path = os.path.join(run_dir, "records.jsonl")
        self._public_path = os.path.join(run_dir, "records_public.jsonl")
        self._full = open(self._full_path, "a", encoding="utf-8")
        self._public = open(self._public_path, "a", encoding="utf-8")

    def log(self, result: DocRunResult) -> None:
        public_record = result.to_public_dict()
        public_record["run_id"] = self.run_id
        self._public.write(
            json.dumps(public_record, ensure_ascii=False) + "\n")
        full_record = result.to_dict()
        if not self.store_text:
            full_record.pop("text_in", None)
            full_record.pop("text_out", None)
        full_record["run_id"] = self.run_id
        self._full.write(json.dumps(full_record, ensure_ascii=False) + "\n")
        self.records += 1
        if self.records % 25 == 0:
            self.flush()

    def flush(self) -> None:
        self._full.flush()
        self._public.flush()

    def close(self) -> None:
        self.flush()
        self._full.close()
        self._public.close()

    def write_summary(self, payload: Dict[str, Any],
                      filename: str = "summary.json") -> str:
        path = os.path.join(self.run_dir, filename)
        write_json(path, payload)
        return path

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
