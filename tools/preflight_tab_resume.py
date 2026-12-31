"""Minimal DeepSeek account/endpoint preflight for TAB resume.

只读取环境变量中的密钥；不输出、不记录密钥内容。
通过 DeepSeek /user/balance 鉴权端点确认账户余额与 API 可用性；
不发起计费模型调用。
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import urllib.error
import urllib.request


def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    key = os.environ.get("AMO_DEID_API_KEY", "").strip()
    base_url = os.environ.get(
        "AMO_DEID_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("AMO_DEID_MODEL", "deepseek-chat")
    result = {
        "checked_at": now_iso(),
        "provider": "deepseek",
        "base_url_host": base_url,
        "model": model,
        "key_present": bool(key),
        "key_logged": False,
        "billable_api_calls": 0,
        "endpoint": "/user/balance",
    }
    if not key:
        result.update({"ok": False, "error": "AMO_DEID_API_KEY 未设置"})
    else:
        request = urllib.request.Request(
            base_url + "/user/balance",
            headers={"Authorization": "Bearer {}".format(key),
                     "Accept": "application/json"},
            method="GET")
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                body = response.read().decode("utf-8", errors="replace")
                status = int(response.status)
            payload = json.loads(body)
            infos = []
            for item in payload.get("balance_infos", []) or []:
                infos.append({
                    "currency": item.get("currency"),
                    "total_balance": item.get("total_balance"),
                    "granted_balance": item.get("granted_balance"),
                    "topped_up_balance": item.get("topped_up_balance"),
                })
            available = bool(payload.get("is_available"))
            positive = False
            for item in infos:
                try:
                    if float(item.get("total_balance") or 0) > 0:
                        positive = True
                except (TypeError, ValueError):
                    pass
            result.update({
                "ok": status == 200 and available and positive,
                "http_status": status,
                "is_available": available,
                "balance_infos": infos,
            })
            if not result["ok"]:
                result["error"] = "is_available=false 或 total_balance<=0"
        except urllib.error.HTTPError as exc:
            result.update({
                "ok": False, "http_status": int(exc.code),
                "error_type": "http_error",
                "error": "HTTP {}".format(int(exc.code)),
            })
        except Exception as exc:
            result.update({
                "ok": False, "error_type": type(exc).__name__,
                "error": type(exc).__name__,
            })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2,
                  sort_keys=True)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
