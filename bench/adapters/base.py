"""Adapter contract.

One interface, three implementations. Application code and eval code never
learn which vendor answered -- that is what keeps swap cost low (docs/01 §5,
"concentration risk") and what stops a prompt from being accidentally tuned to
one model's quirks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Completion:
    """A single model response plus everything needed to bill and time it."""
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0        # billed as output; the hidden cost driver
    ttft_ms: float = 0.0             # time to first token
    e2e_ms: float = 0.0
    model_id: str = ""
    finish_reason: str = "stop"
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def billed_output_tokens(self) -> int:
        # Reasoning tokens are output tokens. Counting them separately in the
        # report is how C-E7 (cost) gets tested honestly.
        return self.completion_tokens + self.reasoning_tokens

    @property
    def tpot_ms(self) -> float:
        """Time per output token, excluding prefill."""
        n = max(self.billed_output_tokens - 1, 1)
        return max(self.e2e_ms - self.ttft_ms, 0.0) / n


@dataclass
class Usage:
    """Rolling efficiency accumulator for a run."""
    calls: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    wall_ms: float = 0.0
    ttfts: list[float] = field(default_factory=list)
    e2es: list[float] = field(default_factory=list)

    def add(self, c: Completion) -> None:
        self.calls += 1
        if not c.ok:
            self.errors += 1
            return
        self.prompt_tokens += c.prompt_tokens
        self.completion_tokens += c.completion_tokens
        self.reasoning_tokens += c.reasoning_tokens
        self.wall_ms += c.e2e_ms
        self.ttfts.append(c.ttft_ms)
        self.e2es.append(c.e2e_ms)


class Adapter(Protocol):
    spec: Any

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        decode: Any = None,
        item_meta: dict[str, Any] | None = None,
    ) -> Completion:
        ...


class Timer:
    """Wall-clock in ms. Uses perf_counter so it is monotonic."""

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0

    def lap(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0
