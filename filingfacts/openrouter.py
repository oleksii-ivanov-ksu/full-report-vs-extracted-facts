import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from . import textproc as p

ROOT = Path(__file__).resolve().parents[1]
RETRY_STATUSES = {429, 500, 502, 503, 504}


def load_env(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def model_id(alias):
    load_env()
    defaults = {"astra": "openai/gpt-6-astra", "opus": "anthropic/claude-opus-5.5",
                "gemini": "google/gemini-3.8-flash"}
    return os.environ.get("MODEL_" + alias.upper()) or defaults[alias]


def request(alias, system, body, max_tokens):
    payload = {"model": model_id(alias), "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": body if isinstance(body, str) else p.compact(body)}]}
    if os.environ.get("REASONING_EFFORT"):
        payload["reasoning"] = {"effort": os.environ["REASONING_EFFORT"]}
    return payload


def call(payload, attempts=3, timeout=600):
    load_env()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
    url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
    record = {}
    for number in range(1, attempts + 1):
        started = time.monotonic()
        record = {"requested_model": payload["model"], "request_sha256": p.digest(p.compact(payload)), "usage": None}
        try:
            req = urllib.request.Request(url, data=p.compact(payload).encode(),
                                         headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = json.load(response)
            choice = (raw.get("choices") or [{}])[0]
            content = choice.get("message", {}).get("content") or ""
            record.update(status="ok", returned_model=raw.get("model"), usage=raw.get("usage"))
            try:
                record["parsed"] = p.parse_json(content)
            except (ValueError, TypeError):
                record.update(status="invalid_json", content=content)
            if choice.get("finish_reason") == "length":
                record["status"] = "truncated"
        except urllib.error.HTTPError as error:
            record.update(status="http_error", http_status=error.code)
        except Exception as error:
            record.update(status="transport_error", error_type=type(error).__name__)
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if record["status"] == "http_error" and record.get("http_status") in RETRY_STATUSES and number < attempts:
            time.sleep(10 * number)
            continue
        break
    return record
