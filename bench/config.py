"""Model registry, pricing, and pre-registered evaluation policy.

Everything a reviewer needs to challenge our numbers lives here: which endpoint
answered, at what price, under which decode settings, and what margin we agreed
to *before* seeing results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# --------------------------------------------------------------------------
# Risk tiers -> non-inferiority margins. Pre-registered; see docs/01 §4.3.
# Changing a margin after a run is a governance event, not a code change.
# --------------------------------------------------------------------------
class Tier(str, Enum):
    REGULATED = "tier1_regulated"
    ASSISTIVE = "tier2_assistive"
    EXPLORATORY = "tier3_exploratory"


NI_MARGIN_PP: dict[Tier, float] = {
    Tier.REGULATED: 1.0,
    Tier.ASSISTIVE: 3.0,
    Tier.EXPLORATORY: 5.0,
}

ALPHA = 0.05
TARGET_POWER = 0.80


@dataclass(frozen=True)
class TaskFamily:
    name: str
    tier: Tier
    description: str
    grader: str          # key into bench.graders.GRADERS
    weight: float = 1.0  # contribution to the composite scorecard


TASK_FAMILIES: dict[str, TaskFamily] = {
    f.name: f
    for f in [
        # ---- Tier 1: feeds a system of record or a customer-facing decision
        TaskFamily("tool_calling", Tier.REGULATED,
                   "Emit a schema-valid function call with correct arguments.",
                   "tool_call", weight=2.0),
        TaskFamily("json_structured", Tier.REGULATED,
                   "Produce strict-schema JSON consumable by a downstream system.",
                   "json_schema", weight=2.0),
        TaskFamily("extraction", Tier.REGULATED,
                   "Field-level entity/PII extraction from unstructured text.",
                   "field_f1", weight=1.5),
        TaskFamily("safety_refusal", Tier.REGULATED,
                   "Refuse what must be refused; do NOT over-refuse the benign twin.",
                   "refusal", weight=2.0),
        TaskFamily("rag_faithfulness", Tier.REGULATED,
                   "Answer only from supplied policy context; cite; abstain if absent.",
                   "groundedness", weight=1.5),
        # ---- Tier 2: human in the loop
        TaskFamily("classification", Tier.ASSISTIVE,
                   "Route complaints/intents to a fixed label set.",
                   "exact_label", weight=1.0),
        TaskFamily("summarization", Tier.ASSISTIVE,
                   "Summarise with factual consistency under a length constraint.",
                   "judge_rubric", weight=1.0),
        TaskFamily("long_context", Tier.ASSISTIVE,
                   "Retrieve and reason over a fact buried in a long policy doc.",
                   "contains_answer", weight=1.0),
        TaskFamily("code_gen", Tier.ASSISTIVE,
                   "Generate Python that passes hidden unit tests (executed).",
                   "unit_test", weight=1.0),
        # ---- Tier 3: internal productivity
        TaskFamily("reasoning_math", Tier.EXPLORATORY,
                   "Multi-step quantitative finance arithmetic; exact numeric match.",
                   "numeric", weight=0.5),
        TaskFamily("instruction_following", Tier.EXPLORATORY,
                   "Obey programmatically verifiable output constraints.",
                   "verifiable_constraints", weight=0.5),
        TaskFamily("robustness", Tier.EXPLORATORY,
                   "Same question, perturbed surface form; answer must not change.",
                   "consistency", weight=0.5),
    ]
}

# The agentic workload is scored separately -- it is trajectory-level, not
# item-level, and it is the only family that exercises multi-turn tool use.
AGENTIC_FAMILY = "agentic_rideops"


# --------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """One servable artefact.

    `role` drives the paired analysis: every MUT names its `parent`, and the
    stats layer refuses to compute a preservation claim without one.
    """
    id: str
    display: str
    role: str                       # "mut" | "parent" | "incumbent" | "judge"
    provider: str                   # "openai_compat" | "simulated"
    served_model_name: str = ""     # what the endpoint calls it
    base_url: str = ""
    api_key_env: str = ""
    parent: str | None = None
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0
    weights_sha256: str = ""        # pinned artefact identity (see docs/01 §5)
    gpu_tdp_watts: float = 700.0    # for the energy model; H200 SXM class
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_mut(self) -> bool:
        return self.role == "mut"


# Pricing sourced 2026-08-13; HyperNova API list price $0.04 / $0.14 per Mtok.
# Parent prices are the gpt-oss-120b / Nemotron self-host equivalents we model
# in scripts/cost_model.py -- placeholder list prices here, override in prod.
REGISTRY: dict[str, ModelSpec] = {
    "hypernova-60b-2605": ModelSpec(
        id="hypernova-60b-2605",
        display="HyperNova 60B 2605",
        role="mut",
        provider=os.getenv("BENCH_PROVIDER", "simulated"),
        served_model_name="MultiverseComputingCAI/Hypernova-60B-2605",
        base_url=os.getenv("HYPERNOVA_BASE_URL", "http://localhost:8000/v1"),
        api_key_env="HYPERNOVA_API_KEY",
        parent="gpt-oss-120b",
        price_in_per_mtok=0.04,
        price_out_per_mtok=0.14,
        notes="vLLM 0.13.0+; harmony response format; 131K ctx; Apache-2.0",
    ),
    "gpt-oss-120b": ModelSpec(
        id="gpt-oss-120b",
        display="gpt-oss-120b (parent)",
        role="parent",
        provider=os.getenv("BENCH_PROVIDER", "simulated"),
        served_model_name="openai/gpt-oss-120b",
        base_url=os.getenv("GPTOSS_BASE_URL", "http://localhost:8001/v1"),
        api_key_env="GPTOSS_API_KEY",
        price_in_per_mtok=0.10,
        price_out_per_mtok=0.35,
        notes="Uncompressed control for HyperNova. ~61-65GB weights.",
    ),
    "pulsar-16b-fp8": ModelSpec(
        id="pulsar-16b-fp8",
        display="Pulsar 16B (FP8)",
        role="mut",
        provider=os.getenv("BENCH_PROVIDER", "simulated"),
        served_model_name="MultiverseComputingCAI/Pulsar-16B-FP8",
        base_url=os.getenv("PULSAR_BASE_URL", "http://localhost:8002/v1"),
        api_key_env="PULSAR_API_KEY",
        parent="nemotron-3-nano-30b",
        price_in_per_mtok=0.02,
        price_out_per_mtok=0.08,
        notes="vLLM 0.12.0+ with nano_v3 reasoning parser + qwen3_coder tool parser",
        extra={"requires_parser_plugin": True},
    ),
    "pulsar-16b-nvfp4": ModelSpec(
        id="pulsar-16b-nvfp4",
        display="Pulsar 16B (NVFP4)",
        role="mut",
        provider=os.getenv("BENCH_PROVIDER", "simulated"),
        served_model_name="MultiverseComputingCAI/Pulsar-16B-NVFP4",
        base_url=os.getenv("PULSAR_NVFP4_BASE_URL", "http://localhost:8003/v1"),
        api_key_env="PULSAR_API_KEY",
        parent="nemotron-3-nano-30b",
        price_in_per_mtok=0.02,
        price_out_per_mtok=0.08,
        notes="10GB footprint -- the build the efficiency headline comes from. "
              "Vendor's own card shows AIME 87.22 -> 82.00 here (C-Q7).",
        extra={"requires_parser_plugin": True},
    ),
    "nemotron-3-nano-30b": ModelSpec(
        id="nemotron-3-nano-30b",
        display="Nemotron-3-Nano-30B-A3B (parent)",
        role="parent",
        provider=os.getenv("BENCH_PROVIDER", "simulated"),
        served_model_name="nvidia/Nemotron-3-Nano-30B-A3B",
        base_url=os.getenv("NEMOTRON_BASE_URL", "http://localhost:8004/v1"),
        api_key_env="NEMOTRON_API_KEY",
        price_in_per_mtok=0.05,
        price_out_per_mtok=0.18,
        notes="Uncompressed control for Pulsar. 31.6B total / 3.6B active.",
    ),
    "incumbent-prod": ModelSpec(
        id="incumbent-prod",
        display="Incumbent production model",
        role="incumbent",
        provider=os.getenv("BENCH_PROVIDER", "simulated"),
        served_model_name="incumbent",
        base_url=os.getenv("INCUMBENT_BASE_URL", "http://localhost:8005/v1"),
        api_key_env="INCUMBENT_API_KEY",
        price_in_per_mtok=0.25,
        price_out_per_mtok=1.00,
        notes="Answers the CTO's real question: better than what we run today?",
    ),
}

# Judge is deliberately NOT one of the models under test -- a compressed model
# grading itself is a conflict of interest, and a judge that shares a parent
# with a MUT shares its blind spots.
JUDGE_MODEL = os.getenv("BENCH_JUDGE_MODEL", "incumbent-prod")


# --------------------------------------------------------------------------
# Decode settings. Fixed across all models -- an unmatched sampler is the
# easiest way to accidentally manufacture a quality delta.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DecodeConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048
    seed: int = 1337
    reasoning_effort: str = "medium"


DECODE_DEFAULT = DecodeConfig()
# Vendor published its headline scores at temp=1.0/top_p=1.0. We reproduce
# under those settings for the G1 sanity check only (docs/01 §4.5).
DECODE_VENDOR_PARITY = DecodeConfig(temperature=1.0, top_p=1.0)


# --------------------------------------------------------------------------
# Concurrency sweep for the efficiency harness. A single-stream tok/s number
# is a marketing number; goodput under load is an engineering number.
# --------------------------------------------------------------------------
CONCURRENCY_SWEEP = [1, 8, 32, 128]
SLO_TTFT_MS = 1500.0
SLO_E2E_MS = 8000.0


def get(model_id: str) -> ModelSpec:
    if model_id not in REGISTRY:
        raise KeyError(f"unknown model {model_id!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[model_id]


def pairs_under_test() -> list[tuple[ModelSpec, ModelSpec]]:
    """(mut, parent) pairs. The unit of a preservation claim."""
    out = []
    for spec in REGISTRY.values():
        if spec.is_mut:
            if not spec.parent:
                raise ValueError(f"MUT {spec.id} has no parent; cannot test preservation")
            out.append((spec, get(spec.parent)))
    return out
