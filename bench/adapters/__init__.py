"""Adapter factory."""
from __future__ import annotations

from typing import Any

from .base import Adapter, Completion, Timer, Usage
from .simulated import SimulatedAdapter

__all__ = ["Adapter", "Completion", "Timer", "Usage", "SimulatedAdapter", "build"]


def build(spec: Any, **kwargs: Any) -> Adapter:
    """Return the adapter the registry says this model uses.

    Live mode is opt-in (BENCH_PROVIDER=openai_compat). Defaulting to simulated
    means an accidental `python -m bench.runner` can never spend money or hit a
    vendor endpoint, and can never be mistaken for a real result -- every
    simulated record is stamped `simulated: true` all the way into the report.
    """
    provider = spec.provider
    if provider == "simulated":
        return SimulatedAdapter(spec, **kwargs)
    if provider == "openai_compat":
        from .openai_compat import OpenAICompatAdapter
        return OpenAICompatAdapter(spec, **kwargs)
    raise ValueError(f"unknown provider {provider!r} for model {spec.id}")
