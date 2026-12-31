"""最小 LLM 客户端（标准库 urllib，OpenAI 兼容 chat/completions）。

安全与成本约束：
- API key 只从环境变量读取，绝不写入代码、日志或运行记录；
- 调用次数与累计费用双上限，任一触发立即抛 BudgetExceeded；
- 只接受 JSON 输出，解析失败抛 LLMError，由调用方安全停止。
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
# 仅供参考的默认单价（人民币/百万 token），实际以供应商为准
DEFAULT_PRICE_IN = 1.0
DEFAULT_PRICE_OUT = 4.0


class LLMError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_cny": round(self.cost_cny, 6),
        }


def _strip_code_fence(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class ChatClient:
    def __init__(
        self,
        api_key_env: str = "AMO_DEID_API_KEY",
        base_url_env: str = "AMO_DEID_BASE_URL",
        model_env: str = "AMO_DEID_MODEL",
        model: Optional[str] = None,
        max_calls: int = 600,
        max_cost_cny: float = 3.0,
        price_in: float = DEFAULT_PRICE_IN,
        price_out: float = DEFAULT_PRICE_OUT,
        timeout: float = 90.0,
    ) -> None:
        self._api_key_env = api_key_env
        self._base_url = os.environ.get(base_url_env, DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get(model_env, DEFAULT_MODEL)
        self.max_calls = max_calls
        self.max_cost_cny = max_cost_cny
        self.price_in = price_in
        self.price_out = price_out
        self.timeout = timeout
        self.usage = Usage()
        # 保留每次调用的元数据（不含消息正文/密钥），供逐文档成本与失败诊断
        self.call_log: List[Dict[str, Any]] = []
        self.context: Dict[str, Any] = {}

    # -- 状态 ---------------------------------------------------------------
    @property
    def api_key(self) -> Optional[str]:
        value = os.environ.get(self._api_key_env)
        return value.strip() if value else None

    @property
    def key_available(self) -> bool:
        return self.api_key is not None

    def preflight(self, connect_timeout: float = 8.0) -> Tuple[bool, str]:
        """调用前的快速自检：key 有效性（占位符）+ 端点 TCP 可达性。"""
        import socket
        import urllib.parse

        key = self.api_key
        if not key:
            return False, "未设置环境变量 {}".format(self._api_key_env)
        lowered = key.lower()
        if key.strip().startswith("<") or "your-key" in lowered \
                or "xxx" in lowered or len(key) < 16:
            return False, "API key 看起来是占位符或长度异常，请填入真实 key"
        parsed = urllib.parse.urlparse(self._base_url)
        host = parsed.hostname
        if not host:
            return False, "base_url 非法：{}".format(self._base_url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            sock = socket.create_connection((host, port), timeout=connect_timeout)
            sock.close()
        except Exception as exc:
            return False, "无法连接 {}:{}（{}）。若本机无法直连该端点，请改用可达的\
OpenAI 兼容端点或配置 HTTPS_PROXY".format(host, port, type(exc).__name__)
        return True, "ok"

    def _ensure_budget(self) -> None:
        if self.usage.calls >= self.max_calls:
            raise BudgetExceeded(
                "调用次数达到上限 {}，已停止".format(self.max_calls))
        if self.usage.cost_cny >= self.max_cost_cny:
            raise BudgetExceeded(
                "累计费用达到上限 {:.2f} 元，已停止".format(self.max_cost_cny))

    def _account(self, usage: Dict[str, Any]) -> None:
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        self.usage.calls += 1
        self.usage.prompt_tokens += prompt
        self.usage.completion_tokens += completion
        self.usage.cost_cny += (
            prompt / 1e6 * self.price_in + completion / 1e6 * self.price_out)
        if self.usage.cost_cny > self.max_cost_cny:
            raise BudgetExceeded(
                "累计费用 {:.4f} 元超过上限 {:.2f} 元".format(
                    self.usage.cost_cny, self.max_cost_cny))

    @staticmethod
    def _truncated_output_diagnostics(content: str) -> Dict[str, Any]:
        """截断输出的轻量诊断（只存计数，不保存原文）。"""
        patterns = {
            "suggestions": r'"suggestions"\s*:',
            "issues": r'"issues"\s*:',
            "new_spans": r'"new_spans"\s*:',
            "rationale": r'"rationale"\s*:',
            "evidence": r'"evidence"\s*:',
            "reason": r'"reason"\s*:',
            "entity_id": r'"entity_id"\s*:',
            "entity_type": r'"entity_type"\s*:',
            "text": r'"text"\s*:',
        }
        return {
            "chars": len(content),
            "field_occurrences": {
                key: len(re.findall(pattern, content))
                for key, pattern in patterns.items()},
            "endswith_json_brace": content.rstrip().endswith("}"),
        }

    # -- 调用 ---------------------------------------------------------------
    def chat_json(self, messages: List[Dict[str, str]],
                  temperature: float = 0.0,
                  max_tokens: Optional[int] = None) -> Dict[str, Any]:
        started = time.time()
        entry: Dict[str, Any] = {
            "call_index": len(self.call_log) + 1,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": self.model,
            "context": dict(getattr(self, "context", {}) or {}),
            "request_chars": 0,
            "max_tokens": max_tokens,
            "http_status": None,
            "ok": False,
            "error_type": "",
            "error": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_cny": 0.0,
            "finish_reason": "",
            "completion_chars": 0,
            "json_valid": False,
            "latency_ms": 0.0,
        }
        try:
            key = self.api_key
            if not key:
                raise LLMError(
                    "未检测到环境变量 {}，无法调用模型".format(
                        self._api_key_env))
            self._ensure_budget()

            payload_dict = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            }
            if max_tokens is not None:
                payload_dict["max_tokens"] = int(max_tokens)
            request_text = json.dumps(payload_dict)
            entry["request_chars"] = len(request_text)
            payload = request_text.encode("utf-8")
            request = urllib.request.Request(
                "{}/chat/completions".format(self._base_url),
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer {}".format(key),
                },
                method="POST")

            try:
                with urllib.request.urlopen(
                        request, timeout=self.timeout) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode(
                        "utf-8", errors="replace")[:200]
                except Exception:
                    detail = ""
                entry["http_status"] = int(exc.code)
                entry["error_type"] = "http_error"
                raise LLMError(
                    "HTTP {}: {}".format(exc.code, detail)) from None
            except urllib.error.URLError as exc:
                entry["error_type"] = (
                    "timeout" if "timed out" in str(exc.reason).lower()
                    else "url_error")
                raise LLMError("网络错误：{}".format(exc.reason)) from None
            except Exception as exc:  # 超时等
                entry["error_type"] = (
                    "timeout" if isinstance(exc, TimeoutError)
                    or "timed out" in str(exc).lower()
                    else type(exc).__name__)
                raise LLMError(
                    "调用异常 {}: {}".format(
                        type(exc).__name__, exc)) from None

            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                entry["error_type"] = "response_json_decode"
                raise LLMError("响应不是合法 JSON") from None
            if not isinstance(data, dict) or "choices" not in data:
                entry["error_type"] = "missing_choices"
                raise LLMError("响应缺少 choices 字段")

            usage = data.get("usage", {}) or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(
                usage.get("completion_tokens", 0) or 0)
            entry["prompt_tokens"] = prompt_tokens
            entry["completion_tokens"] = completion_tokens
            entry["cost_cny"] = round(
                prompt_tokens / 1e6 * self.price_in +
                completion_tokens / 1e6 * self.price_out, 6)
            try:
                choice = data["choices"][0]
                content = choice["message"]["content"]
                entry["finish_reason"] = str(
                    choice.get("finish_reason", "") or "")
            except (KeyError, IndexError, TypeError):
                entry["error_type"] = "missing_message_content"
                raise LLMError("响应缺少 message.content") from None
            if not isinstance(content, str):
                entry["error_type"] = "non_string_content"
                raise LLMError("响应 message.content 不是字符串")
            entry["completion_chars"] = len(content)
            self._account(usage)
            if entry["finish_reason"] == "length":
                # 截断输出一律视为无效审计，即使碰巧可被 JSON 解析
                entry["error_type"] = "output_truncated"
                entry["truncated_output_diagnostics"] = (
                    self._truncated_output_diagnostics(content))
                raise LLMError("模型输出因长度上限被截断（finish_reason=length）")

            try:
                parsed = json.loads(_strip_code_fence(content))
            except json.JSONDecodeError:
                entry["error_type"] = "output_json_decode"
                raise LLMError(
                    "模型输出不是合法 JSON（已尝试去除代码围栏）") from None
            if not isinstance(parsed, dict):
                entry["error_type"] = "output_json_not_object"
                raise LLMError("模型输出 JSON 顶层必须是对象")
            entry["json_valid"] = True
            entry["ok"] = True
            return parsed
        except LLMError as exc:
            if not entry["error_type"]:
                entry["error_type"] = "llm_error"
            entry["error"] = str(exc)[:300]
            raise
        except BudgetExceeded as exc:
            entry["error_type"] = "budget_exceeded"
            entry["error"] = str(exc)[:300]
            raise
        except Exception as exc:
            if not entry["error_type"]:
                entry["error_type"] = type(exc).__name__
            entry["error"] = str(exc)[:300]
            raise
        finally:
            entry["latency_ms"] = round((time.time() - started) * 1000, 1)
            self._last_latency_ms = entry["latency_ms"]
            self.call_log.append(entry)

    @property
    def last_latency_ms(self) -> float:
        return getattr(self, "_last_latency_ms", 0.0)
