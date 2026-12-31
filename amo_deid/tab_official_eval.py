"""TAB 官方评价框架适配器。

优先直接调用官方仓库 ``data/TAB_repo/evaluation.py`` 中的 GoldCorpus /
MaskedDocument / evaluate，不重写其指标定义，也不使用临床 IE 模型。

依赖说明：
- 官方 evaluation.py 依赖 numpy / pandas / spacy / intervaltree / tqdm，并要求
  spaCy 模型（默认 en_core_web_md）。
- 当前主环境零依赖、`.venv_ner` 仅有 numpy/tqdm，尚未安装 spaCy/Presidio
  与 spaCy 模型（属于需确认的大型依赖下载）。因此本适配器在缺少这些依赖时
  注入**最小兼容 shim**，使官方 evaluation.py 能离线运行工程测试；shim 只
  影响 spaCy 词性标注（POS 忽略集合）与 intervaltree 查询，不改变官方
  recall / precision / F1 的计数与定义。安装真实依赖后，同一适配器会优先
  使用真实 spacy / intervaltree / numpy，无需修改调用代码。
- 返回结果中附带 backend 信息，调用方需在报告中注明本次是否为 shim 后端。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import types
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_TAB_REPO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "TAB_repo")

_DET_WORDS = {"the", "a", "an", "this", "that", "these", "those"}
_CCONJ_WORDS = {"and", "or", "but", "nor", "yet", "so"}
_ADP_WORDS = {
    "of", "in", "on", "at", "for", "to", "from", "by", "with", "about", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "against", "among", "around", "without", "within", "under",
    "over", "per", "via", "upon",
}
_PART_WORDS = {"to", "not", "n't", "'s", "'re", "'ve", "'ll", "'d"}
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class _ShimToken:
    __slots__ = ("text", "idx", "lower_", "pos_")

    def __init__(self, text: str, idx: int) -> None:
        self.text = text
        self.idx = idx
        self.lower_ = text.lower()
        if self.lower_ in _DET_WORDS:
            self.pos_ = "DET"
        elif self.lower_ in _CCONJ_WORDS:
            self.pos_ = "CCONJ"
        elif self.lower_ in _PART_WORDS:
            self.pos_ = "PART"
        elif self.lower_ in _ADP_WORDS:
            self.pos_ = "ADP"
        else:
            self.pos_ = "NOUN"

    def __len__(self) -> int:
        return len(self.text)


class _ShimSpan:
    def __init__(self, tokens: Iterable[_ShimToken]) -> None:
        self._tokens = list(tokens)

    def __iter__(self):
        return iter(self._tokens)

    def __len__(self) -> int:
        return len(self._tokens)


class _ShimSpacyDoc:
    def __init__(self, text: str) -> None:
        self.text = text
        self._tokens = [
            _ShimToken(match.group(0), match.start())
            for match in _TOKEN_RE.finditer(text)
        ]

    def char_span(self, start: int, end: int,
                  alignment_mode: str = "contract") -> _ShimSpan:
        # 官方代码只用 alignment_mode="expand"：包含与 [start, end) 有重叠的 token
        tokens = [
            token for token in self._tokens
            if token.idx < end and token.idx + len(token) > start
        ]
        return _ShimSpan(tokens)


def _make_spacy_shim() -> types.ModuleType:
    module = types.ModuleType("spacy")
    module.__version__ = "shim-for-tab-offline"
    tokens_module = types.ModuleType("spacy.tokens")
    tokens_module.Doc = _ShimSpacyDoc
    module.tokens = tokens_module

    def _load(model_name: str = "en_core_web_md"):
        def _nlp(text: str) -> _ShimSpacyDoc:
            return _ShimSpacyDoc(text)
        return _nlp

    module.load = _load
    return module


class _ShimIntervalTree:
    def __init__(self) -> None:
        self._items: List[Tuple[int, int, Any]] = []

    def __setitem__(self, key: slice, value: Any) -> None:
        self._items.append((int(key.start), int(key.stop), value))

    def __getitem__(self, key: slice):
        start, stop = int(key.start), int(key.stop)
        return {
            item for item in self._items
            if item[0] < stop and item[1] > start
        }

    def __len__(self) -> int:
        return len(self._items)


def _make_intervaltree_shim() -> types.ModuleType:
    module = types.ModuleType("intervaltree")
    module.IntervalTree = _ShimIntervalTree
    return module


def _make_pandas_shim() -> types.ModuleType:
    module = types.ModuleType("pandas")
    module.__version__ = "shim-for-tab-offline"
    return module


def _make_numpy_shim() -> types.ModuleType:
    module = types.ModuleType("numpy")
    module.__version__ = "shim-for-tab-offline"
    module.array = lambda values, *args, **kwargs: list(values)
    return module


def _make_tqdm_shim() -> types.ModuleType:
    module = types.ModuleType("tqdm")

    def _tqdm(iterable, *args, **kwargs):
        return iterable

    module.tqdm = _tqdm
    return module


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def load_official_evaluation_module(
    repo_dir: Optional[str] = None,
    allow_shims: bool = True,
) -> Tuple[types.ModuleType, Dict[str, Any]]:
    """导入官方 evaluation.py；缺失重型依赖时按需注入最小 shim。"""
    target_dir = repo_dir or DEFAULT_TAB_REPO_DIR
    module_path = os.path.join(target_dir, "evaluation.py")
    if not os.path.exists(module_path):
        raise FileNotFoundError("未找到官方 evaluation.py：{}".format(module_path))
    shims: List[str] = []
    shim_factories = (
        ("spacy", _make_spacy_shim),
        ("intervaltree", _make_intervaltree_shim),
        ("pandas", _make_pandas_shim),
        ("numpy", _make_numpy_shim),
        ("tqdm", _make_tqdm_shim),
    )
    for name, factory in shim_factories:
        if name in sys.modules:
            continue
        if _module_available(name):
            continue
        if not allow_shims:
            raise ImportError(
                "缺少官方评价依赖 {}，且 allow_shims=False".format(name))
        sys.modules[name] = factory()
        shims.append(name)
    spec = importlib.util.spec_from_file_location(
        "tab_official_evaluation", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载官方 evaluation.py：{}".format(module_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backend = {
        "module_path": os.path.abspath(module_path),
        "shims_used": shims,
        "uses_real_spacy": "spacy" not in shims,
    }
    return module, backend


class TabOfficialEvaluator:
    """用官方 evaluation.py 评价掩码 span（文档级输入 masked_spans）。"""

    def __init__(self,
                 gold_json_path: str,
                 doc_ids: Optional[Sequence[str]] = None,
                 repo_dir: Optional[str] = None,
                 spacy_model: str = "en_core_web_md",
                 rounding: int = 6,
                 allow_shims: bool = True) -> None:
        self.gold_json_path = os.path.abspath(gold_json_path)
        self.doc_ids_requested = (list(doc_ids)
                                   if doc_ids is not None else None)
        self.rounding = rounding
        self.module, self.backend = load_official_evaluation_module(
            repo_dir=repo_dir, allow_shims=allow_shims)
        self._temp_gold_path: Optional[str] = None
        target_path = self.gold_json_path
        if doc_ids is not None:
            with open(self.gold_json_path, "r", encoding="utf-8") as handle:
                raw_docs = json.load(handle)
            wanted = set(doc_ids)
            subset = [doc for doc in raw_docs
                      if isinstance(doc, dict) and doc.get("doc_id") in wanted]
            found = {doc.get("doc_id") for doc in subset}
            missing = sorted(wanted - found)
            if missing:
                raise ValueError("doc_ids 不存在于 TAB 文件：{}".format(
                    ",".join(missing)))
            handle = tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False, encoding="utf-8")
            try:
                json.dump(subset, handle, ensure_ascii=False)
            finally:
                handle.close()
            self._temp_gold_path = handle.name
            target_path = handle.name
        with contextlib.redirect_stdout(io.StringIO()):
            self.corpus = self.module.GoldCorpus(
                target_path, spacy_model=spacy_model)
        self.doc_ids = sorted(self.corpus.documents.keys())
        self.spacy_model = spacy_model

    def evaluate(self,
                 masked_spans_by_doc: Dict[str, Sequence[Tuple[int, int]]],
                 rounding: Optional[int] = None) -> Dict[str, Any]:
        if not isinstance(masked_spans_by_doc, dict) or not masked_spans_by_doc:
            raise ValueError("masked_spans_by_doc 必须是非空映射")
        masked_docs = []
        for doc_id, spans in masked_spans_by_doc.items():
            if doc_id not in self.corpus.documents:
                raise ValueError("评价文档不在 GoldCorpus 中：{}".format(doc_id))
            text = self.corpus.documents[doc_id].text
            clean_spans: List[Tuple[int, int]] = []
            if not isinstance(spans, (list, tuple)):
                raise ValueError("{} 的 masked_spans 必须是 (start, end) 列表".format(
                    doc_id))
            for span in spans:
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    raise ValueError("{} 存在非法 span：{!r}".format(
                        doc_id, span))
                start, end = span
                if not isinstance(start, int) or not isinstance(end, int) or \
                        isinstance(start, bool) or isinstance(end, bool):
                    raise ValueError("{} span 偏移必须是整数：{!r}".format(
                        doc_id, span))
                if not (0 <= start < end <= len(text)):
                    raise ValueError("{} span 越界：{}:{}".format(
                        doc_id, start, end))
                clean_spans.append((start, end))
            masked_docs.append(
                self.module.MaskedDocument(doc_id, clean_spans))
        with contextlib.redirect_stdout(io.StringIO()):
            measures = self.module.evaluate(
                self.corpus, masked_docs, use_bert=False, verbose=False,
                rounding=self.rounding if rounding is None else rounding)
        return {
            "measures": measures,
            "n_documents": len(masked_docs),
            "doc_ids": sorted(masked_spans_by_doc.keys()),
            "backend": dict(self.backend),
            "spacy_model": self.spacy_model,
            "gold_json_path": self.gold_json_path,
            "gold_subset_used": self._temp_gold_path is not None,
        }

    def close(self) -> None:
        if self._temp_gold_path and os.path.exists(self._temp_gold_path):
            try:
                os.remove(self._temp_gold_path)
            except OSError:
                pass
            self._temp_gold_path = None

    def __enter__(self) -> "TabOfficialEvaluator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def evaluate_spans_with_official(
    gold_json_path: str,
    masked_spans_by_doc: Dict[str, Sequence[Tuple[int, int]]],
    doc_ids: Optional[Sequence[str]] = None,
    repo_dir: Optional[str] = None,
    spacy_model: str = "en_core_web_md",
) -> Dict[str, Any]:
    with TabOfficialEvaluator(
            gold_json_path, doc_ids=doc_ids, repo_dir=repo_dir,
            spacy_model=spacy_model) as evaluator:
        return evaluator.evaluate(masked_spans_by_doc)
