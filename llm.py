"""
Shared, provider-agnostic helpers for localrelay (stdlib only).

Every backend is an OpenAI-compatible `/chat/completions` endpoint:
- cloud planners: OpenRouter (default), Gemini, OpenAI, or any custom URL
- local workers: llama.cpp `llama-server`, Ollama, LM Studio, vLLM, ...

Configuration comes from an optional JSON file (see `localrelay.example.json`)
plus CLI flags; flags win.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Provider presets
# ---------------------------------------------------------------------------

# Cheap, capable defaults. Model IDs change often: override with
# --cloud-model or the config file. Prices are per 1M tokens (in / out) as
# listed on openrouter.ai in Dec 2026 and are only for the README/--help.
CLOUD_PROVIDERS: dict[str, dict] = {
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "key_env": "OPENROUTER_API_KEY",
        "model": "z-ai/glm-5.3-flash",
        "headers": {"X-Title": "localrelay"},
        "reasoning_style": "openrouter",
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-3.8-flash",
        "reasoning_style": "openai",
    },
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-6-luna",
        "reasoning_style": "openai",
    },
}

OPENROUTER_SUGGESTED_MODELS = {
    "z-ai/glm-5.3-flash": "default: very cheap (~$0.04 / $0.18), 1M context",
    "deepseek/deepseek-v4.1-flash-1017": "cheap, strong at code (~$0.04-0.15 / $0.50-0.60)",
    "openai/gpt-6-luna": "cheap, reliable JSON plans (~$0.10 / $0.50)",
    "nvidia/nemotron-3-ultra-550b-a55b:free": "free tier (rate limited: ~20 req/min, 200 req/day)",
}

LOCAL_PRESETS: dict[str, str] = {
    "llamacpp": "http://127.0.0.1:8080/v1/chat/completions",
    "ollama": "http://127.0.0.1:11434/v1/chat/completions",
    "lmstudio": "http://127.0.0.1:1234/v1/chat/completions",
}
DEFAULT_LOCAL_URL = LOCAL_PRESETS["llamacpp"]


@dataclass
class Endpoint:
    name: str
    url: str
    model: str = "local"
    is_local: bool = True
    api_key: str | None = None
    concurrency: int = 1
    timeout: int = 1200
    retries: int = 0
    headers: dict = field(default_factory=dict)
    reasoning_style: str = "none"  # none | openai | openrouter
    extra_body: dict = field(default_factory=dict)
    repeat_penalty: float = 1.08
    stream: bool = True  # local only: stream tokens (idle timeout + progress)
    progress_every: int = 60  # seconds between progress lines while streaming
    # Optional prices (USD per 1M tokens) used only when the API reports no cost.
    price_in: float | None = None
    price_out: float | None = None


def cloud_endpoint(
    provider: str = "openrouter",
    model: str | None = None,
    url: str | None = None,
    key_env: str | None = None,
    overrides: dict | None = None,
) -> Endpoint:
    """Build a cloud endpoint from a provider preset plus overrides."""
    overrides = dict(overrides or {})
    preset = CLOUD_PROVIDERS.get(provider, {})
    if not preset and not (url or overrides.get("url")):
        known = ", ".join(CLOUD_PROVIDERS)
        raise ValueError(f"Unknown cloud provider '{provider}'. Use one of: {known}, or pass --cloud-url.")
    key_var = key_env or overrides.pop("key_env", None) or preset.get("key_env", "CLOUD_API_KEY")
    return Endpoint(
        name=provider if not (url or overrides.get("url")) else "custom",
        url=url or overrides.pop("url", None) or preset["url"],
        model=model or overrides.pop("model", None) or preset.get("model", ""),
        is_local=False,
        api_key=os.environ.get(key_var, "").strip() or None,
        concurrency=int(overrides.pop("concurrency", 4)),
        timeout=int(overrides.pop("timeout", 300)),
        retries=int(overrides.pop("retries", 2)),
        headers={**preset.get("headers", {}), **overrides.pop("headers", {})},
        reasoning_style=overrides.pop("reasoning_style", preset.get("reasoning_style", "openai")),
        extra_body=overrides.pop("extra_body", {}),
        price_in=overrides.pop("price_in", None),
        price_out=overrides.pop("price_out", None),
    )


def cloud_key_env(provider: str, key_env: str | None = None) -> str:
    return key_env or CLOUD_PROVIDERS.get(provider, {}).get("key_env", "CLOUD_API_KEY")


def local_endpoints(urls: list[str] | None, config_workers: list[dict] | None, concurrency: int | None) -> list[Endpoint]:
    """Local worker pool from --local-api flags (repeatable) or the config file."""
    workers: list[Endpoint] = []
    if urls:
        for i, u in enumerate(urls, start=1):
            workers.append(Endpoint(name=f"local{i}", url=LOCAL_PRESETS.get(u, u), concurrency=concurrency or 1))
    elif config_workers:
        for i, w in enumerate(config_workers, start=1):
            workers.append(
                Endpoint(
                    name=w.get("name", f"local{i}"),
                    url=LOCAL_PRESETS.get(w.get("url", ""), w.get("url", DEFAULT_LOCAL_URL)),
                    model=w.get("model", "local"),
                    concurrency=int(concurrency or w.get("concurrency", 1)),
                    timeout=int(w.get("timeout", 1200)),
                    extra_body=w.get("extra_body", {}),
                    repeat_penalty=float(w.get("repeat_penalty", 1.08)),
                    stream=bool(w.get("stream", True)),
                    api_key=os.environ.get(w["key_env"]) if w.get("key_env") else None,
                )
            )
    else:
        workers.append(Endpoint(name="local1", url=DEFAULT_LOCAL_URL, concurrency=concurrency or 1))
    return workers


def load_config(path: Path | None) -> dict:
    if path is None:
        default = Path.cwd() / "localrelay.json"
        if not default.exists():
            return {}
        path = default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Chat call
# ---------------------------------------------------------------------------

def _read_stream(resp, label: str, t0: float, progress_every: int = 60) -> dict:
    """Collect an OpenAI-style SSE stream into a non-streaming response body."""
    content: list[str] = []
    reasoning = False
    finish = ""
    usage: dict = {}
    model = ""
    chunks = 0
    last_report = t0
    for raw in resp:
        line = raw.decode("utf-8", errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            ev = json.loads(data)
        except json.JSONDecodeError:
            continue
        if ev.get("error"):
            raise RuntimeError(f"stream error: {str(ev['error'])[:300]}")
        model = ev.get("model") or model
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
                chunks += 1
            if delta.get("reasoning_content") or delta.get("reasoning"):
                reasoning = True
                chunks += 1
            finish = ch.get("finish_reason") or finish
        now = time.time()
        if now - last_report >= progress_every:
            last_report = now
            rate = chunks / max(1e-6, now - t0)
            print(f"  ... {label}: ~{chunks} tok in {now - t0:.0f}s ({rate:.2f} tok/s)", flush=True)
    if not usage:
        usage = {"completion_tokens": chunks}
    msg = {"content": "".join(content)}
    if reasoning:
        msg["reasoning_content"] = "(streamed)"
    return {"model": model, "usage": usage, "choices": [{"message": msg, "finish_reason": finish}]}


class BudgetExceeded(RuntimeError):
    pass


class AuthError(RuntimeError):
    pass


def chat(
    ep: Endpoint,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.2,
    reasoning_effort: str | None = None,
    label: str = "",
) -> tuple[str, dict]:
    """One chat completion. Returns (content, usage) with tokens, cost and timing.

    Local endpoints stream by default: the timeout then means "no new token for
    this long" instead of "whole file within this long", so a slow CPU that is
    still making progress is never cut off, and progress is printed.
    """
    stream = ep.is_local and ep.stream
    payload: dict = {
        "model": ep.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if ep.is_local:
        payload["repeat_penalty"] = ep.repeat_penalty
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif reasoning_effort:
        if ep.reasoning_style == "openrouter":
            payload["reasoning"] = {"effort": reasoning_effort}
        elif ep.reasoning_style == "openai":
            payload["reasoning_effort"] = reasoning_effort
    if ep.reasoning_style == "openrouter":
        payload["usage"] = {"include": True}  # ask OpenRouter to report USD cost
    payload.update(ep.extra_body)

    headers = {"Content-Type": "application/json", **ep.headers}
    if ep.api_key:
        headers["Authorization"] = f"Bearer {ep.api_key}"
    data = json.dumps(payload).encode("utf-8")

    attempts = ep.retries + 1
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(ep.url, data=data, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=ep.timeout) as resp:
                if stream:
                    body = _read_stream(resp, label or ep.name, t0, ep.progress_every)
                else:
                    body = json.loads(resp.read().decode("utf-8"))
            if "error" in body and not body.get("choices"):
                raise RuntimeError(f"{ep.name} error: {str(body['error'])[:300]}")
            choice = body["choices"][0]
            msg = choice.get("message", {}) or {}
            content = (msg.get("content") or "").strip()
            u = body.get("usage") or {}
            usage = {
                "prompt_tokens": int(u.get("prompt_tokens") or 0),
                "completion_tokens": int(u.get("completion_tokens") or 0),
                "cost_usd": float(u["cost"]) if u.get("cost") is not None else None,
                "finish_reason": choice.get("finish_reason") or "",
                "has_reasoning": bool(msg.get("reasoning_content") or msg.get("reasoning")),
                "seconds": time.time() - t0,
                "model": body.get("model") or ep.model,
            }
            if usage["cost_usd"] is None and ep.price_in is not None and ep.price_out is not None:
                usage["cost_usd"] = (usage["prompt_tokens"] * ep.price_in + usage["completion_tokens"] * ep.price_out) / 1e6
            return content, usage
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            last_exc = RuntimeError(f"HTTP {exc.code} from {ep.name}/{ep.model}: {err_body}")
            if exc.code in {401, 403} and not ep.is_local:
                raise AuthError(
                    f"{ep.name} rejected the API key (HTTP {exc.code}: {err_body}). "
                    "Check that the key is real (not a placeholder), has no quotes or spaces, "
                    "and is set in this same terminal."
                ) from exc
            if exc.code in {408, 429, 500, 502, 503, 504} and attempt < attempts:
                wait = 5 * attempt
                print(f"  [retry {attempt}/{ep.retries}] {ep.name} HTTP {exc.code}, waiting {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise last_exc from exc
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            last_exc = exc
            if attempt < attempts:
                print(f"  [retry {attempt}/{ep.retries}] {ep.name} error: {exc}", flush=True)
                time.sleep(3 * attempt)
    raise RuntimeError(f"{ep.name}/{ep.model} request failed after {attempts} attempt(s): {last_exc}")


# ---------------------------------------------------------------------------
# Usage accounting with optional cloud budget caps
# ---------------------------------------------------------------------------

class Usage:
    """Thread-safe token/cost counter. Cloud calls can be capped by tokens or USD."""

    def __init__(self, max_cloud_tokens: int = 0, max_cloud_usd: float = 0.0):
        self.lock = threading.Lock()
        self.max_cloud_tokens = max_cloud_tokens
        self.max_cloud_usd = max_cloud_usd
        self.data = {
            "cloud_calls": 0, "cloud_prompt_tokens": 0, "cloud_completion_tokens": 0, "cloud_cost_usd": 0.0,
            "local_calls": 0, "local_prompt_tokens": 0, "local_completion_tokens": 0,
        }

    def cloud_tokens(self) -> int:
        return self.data["cloud_prompt_tokens"] + self.data["cloud_completion_tokens"]

    def check_budget(self) -> None:
        with self.lock:
            if self.max_cloud_tokens and self.cloud_tokens() >= self.max_cloud_tokens:
                raise BudgetExceeded(f"cloud token budget reached ({self.cloud_tokens()}/{self.max_cloud_tokens})")
            if self.max_cloud_usd and self.data["cloud_cost_usd"] >= self.max_cloud_usd:
                raise BudgetExceeded(f"cloud USD budget reached (${self.data['cloud_cost_usd']:.4f}/${self.max_cloud_usd})")

    def record(self, usage: dict, is_local: bool) -> None:
        with self.lock:
            k = "local" if is_local else "cloud"
            self.data[f"{k}_calls"] += 1
            self.data[f"{k}_prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.data[f"{k}_completion_tokens"] += usage.get("completion_tokens", 0)
            if not is_local and usage.get("cost_usd"):
                self.data["cloud_cost_usd"] += usage["cost_usd"]

    def call(self, ep: Endpoint, *args, **kwargs) -> tuple[str, dict]:
        """chat() with budget check (cloud only) and usage recording."""
        if not ep.is_local:
            self.check_budget()
        content, usage = chat(ep, *args, **kwargs)
        self.record(usage, ep.is_local)
        return content, usage


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_log_lock = threading.Lock()


def log(msg: str, log_file: Path | None = None) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with _log_lock:
        print(line, flush=True)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\s*\r?\n(.*?)\r?\n```\s*$", stripped, re.DOTALL)
    if m:
        return m.group(1)
    # Opening fence without a closing one (partial output)
    return re.sub(r"^```[a-zA-Z0-9_+-]*\s*\r?\n", "", stripped)


def extract_json_block(text: str) -> dict:
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def has_repetition_loop(text: str) -> bool:
    """Catch obvious low-bit runaway loops (same line repeated many times)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 10:
        return False
    streak = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1] and len(lines[i]) >= 8:
            streak += 1
            if streak >= 6:
                return True
        else:
            streak = 1
    return False


# ---------------------------------------------------------------------------
# Keep the machine awake during long runs (Windows / macOS / Linux)
# ---------------------------------------------------------------------------

@contextmanager
def keep_awake(enabled: bool = True):
    if not enabled:
        yield
        return
    proc = None
    try:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            except Exception:
                pass
        elif sys.platform == "darwin" and shutil.which("caffeinate"):
            proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        elif shutil.which("systemd-inhibit"):
            proc = subprocess.Popen(
                ["systemd-inhibit", "--what=idle:sleep", "--who=localrelay", "--why=long LLM run",
                 "sleep", "infinity"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    except Exception:
        proc = None
    try:
        yield
    finally:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass
        if proc is not None:
            proc.terminate()
