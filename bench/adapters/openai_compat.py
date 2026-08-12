"""OpenAI-compatible adapter.

Covers everything we actually need to test:
  * self-hosted vLLM / SGLang serving the Apache-2.0 weights (preferred path)
  * the CompactifAI API on AWS Marketplace
  * the incumbent production model

Streams by default. Non-streaming TTFT is not TTFT -- it is end-to-end latency
wearing a hat, and reporting it as TTFT would flatter every model equally while
hiding exactly the prefill difference C-E3/C-E4 are about.

Depends only on `requests`; we deliberately avoid a vendor SDK so that no client
library quietly retries, batches, or reshapes a request in a way that would
contaminate a latency measurement.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .base import Adapter, Completion, Timer

try:
    import requests
except ImportError:  # harness still runs in simulated mode without it
    requests = None  # type: ignore


class OpenAICompatAdapter(Adapter):
    def __init__(self, spec: Any, *, stream: bool = True, timeout: float = 300.0) -> None:
        if requests is None:
            raise RuntimeError(
                "requests is required for live mode: pip install -r requirements.txt"
            )
        self.spec = spec
        self.stream = stream
        self.timeout = timeout
        self._session = requests.Session()

    # -- internals ---------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        key = os.getenv(self.spec.api_key_env, "") if self.spec.api_key_env else ""
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def _payload(self, messages, tools, decode) -> dict[str, Any]:
        p: dict[str, Any] = {
            "model": self.spec.served_model_name or self.spec.id,
            "messages": messages,
            "temperature": decode.temperature,
            "top_p": decode.top_p,
            "max_tokens": decode.max_tokens,
            "stream": self.stream,
        }
        if self.stream:
            # vLLM only returns usage on a stream when asked.
            p["stream_options"] = {"include_usage": True}
        if decode.seed is not None:
            p["seed"] = decode.seed
        if tools:
            p["tools"] = tools
            p["tool_choice"] = "auto"
        # gpt-oss / HyperNova honour reasoning_effort; harmless elsewhere but we
        # only send it where the registry says the family supports it.
        if self.spec.extra.get("supports_reasoning_effort", True):
            p["reasoning_effort"] = decode.reasoning_effort
        return p

    # -- public ------------------------------------------------------------
    def complete(self, messages, *, tools=None, decode=None, item_meta=None) -> Completion:
        from ..config import DECODE_DEFAULT

        decode = decode or DECODE_DEFAULT
        url = self.spec.base_url.rstrip("/") + "/chat/completions"
        payload = self._payload(messages, tools, decode)

        try:
            if self.stream:
                return self._complete_streaming(url, payload)
            return self._complete_blocking(url, payload)
        except Exception as exc:  # noqa: BLE001 - an adapter must never crash a run
            return Completion(text="", model_id=self.spec.id, error=f"{type(exc).__name__}: {exc}")

    def _complete_streaming(self, url: str, payload: dict[str, Any]) -> Completion:
        chunks: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        ttft = 0.0
        finish = "stop"

        with Timer() as t:
            resp = self._session.post(
                url, headers=self._headers(), json=payload,
                stream=True, timeout=self.timeout,
            )
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                body = line[6:]
                if body.strip() == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for choice in ev.get("choices", []):
                    delta = choice.get("delta", {}) or {}
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    piece = delta.get("content")
                    if piece:
                        if not ttft:
                            ttft = t.lap()
                        chunks.append(piece)
                    # Reasoning content arrives on a separate field for gpt-oss
                    # style models. It is *not* answer text -- appending it would
                    # corrupt every string-matching grader we have.
                    if delta.get("reasoning_content") and not ttft:
                        ttft = t.lap()
                    for tc in delta.get("tool_calls", []) or []:
                        idx = tc.get("index", 0)
                        slot = tool_acc.setdefault(
                            idx, {"id": tc.get("id", ""), "name": "", "arguments": ""}
                        )
                        fn = tc.get("function", {}) or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                        if not ttft:
                            ttft = t.lap()

        return Completion(
            text="".join(chunks),
            tool_calls=[tool_acc[k] for k in sorted(tool_acc)],
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            reasoning_tokens=int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            ),
            ttft_ms=ttft or t.ms,
            e2e_ms=t.ms,
            model_id=self.spec.id,
            finish_reason=finish,
            raw={"usage": usage},
        )

    def _complete_blocking(self, url: str, payload: dict[str, Any]) -> Completion:
        with Timer() as t:
            resp = self._session.post(
                url, headers=self._headers(), json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {}) or {}
        usage = data.get("usage", {}) or {}
        calls = [
            {
                "id": tc.get("id", ""),
                "name": (tc.get("function") or {}).get("name", ""),
                "arguments": (tc.get("function") or {}).get("arguments", ""),
            }
            for tc in (msg.get("tool_calls") or [])
        ]
        return Completion(
            text=msg.get("content") or "",
            tool_calls=calls,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            reasoning_tokens=int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            ),
            ttft_ms=t.ms,      # honest: blocking mode has no separable TTFT
            e2e_ms=t.ms,
            model_id=self.spec.id,
            finish_reason=choice.get("finish_reason", "stop"),
            raw={"usage": usage},
        )
