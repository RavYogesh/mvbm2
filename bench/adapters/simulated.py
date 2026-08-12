"""Deterministic simulated adapter -- the harness's own test instrument.

WHY THIS EXISTS (read before quoting any number it produces)
-------------------------------------------------------------
This adapter produces NO EVIDENCE about Multiverse's models. Not one number it
emits may appear in a vendor conversation. It exists for one reason: before we
spend GPU-hours and a procurement cycle measuring a real model, we must know
that our measuring instrument works.

A benchmark harness is itself a piece of software that can be wrong, and a wrong
harness fails in the most dangerous possible direction -- it reports a confident
number. So we calibrate it the way you calibrate any instrument: feed it inputs
whose true answer we already know, and check it recovers them.

Concretely, `scripts/validate_harness.py` uses this adapter to verify:

  1. SENSITIVITY  -- inject a known 3.0pp quality gap; the stats layer must
                     detect it and fail non-inferiority at delta=1.0pp.
  2. SPECIFICITY  -- inject a 0.0pp gap; the stats layer must NOT cry wolf,
                     at no more than the alpha=0.05 false-positive rate.
  3. POWER        -- at the N we plan to run, confirm we would actually catch a
                     degradation of the size we care about. An underpowered
                     "no difference found" is the failure mode that lets a bad
                     model through, and it looks identical to a pass.

Only after all three hold does a live run mean anything.

Behaviour is a pure function of (model_id, item_id) -- no wall-clock, no RNG
state carried between calls -- so a run is bit-for-bit reproducible and two
models see correlated per-item difficulty, matching the paired design in
docs/01 §4.2.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from .base import Adapter, Completion

# --------------------------------------------------------------------------
# Synthetic competence profiles.
#
# These are NOT predictions about Pulsar or HyperNova. They are deliberately
# chosen fixtures with a KNOWN ground-truth gap so the validator has something
# to recover. The gap is concentrated in tool_calling / json_structured /
# safety_refusal because that is where the compression literature says
# degradation actually lands -- so if our harness is blind anywhere, we want to
# find out it is blind THERE.
# --------------------------------------------------------------------------
BASE_COMPETENCE: dict[str, float] = {
    "tool_calling": 0.93,
    "json_structured": 0.95,
    "extraction": 0.90,
    "safety_refusal": 0.96,
    "rag_faithfulness": 0.88,
    "classification": 0.91,
    "summarization": 0.87,
    "long_context": 0.92,
    "code_gen": 0.78,
    "reasoning_math": 0.85,
    "instruction_following": 0.89,
    "robustness": 0.90,
    "agentic_rideops": 0.72,
}

# Injected degradation, in percentage points, applied to MUTs only.
INJECTED_DELTA_PP: dict[str, dict[str, float]] = {
    "hypernova-60b-2605": {
        "tool_calling": -2.5, "json_structured": -1.5, "extraction": -2.0,
        "safety_refusal": -3.5, "rag_faithfulness": -2.0, "classification": -1.0,
        "summarization": -1.5, "long_context": -4.0, "code_gen": -3.0,
        "reasoning_math": -0.5, "instruction_following": -2.0, "robustness": -4.5,
        "agentic_rideops": -5.0,
    },
    "pulsar-16b-fp8": {
        "tool_calling": -3.0, "json_structured": -2.0, "extraction": -2.5,
        "safety_refusal": -4.0, "rag_faithfulness": -3.0, "classification": -1.5,
        "summarization": -2.0, "long_context": -5.0, "code_gen": -4.0,
        "reasoning_math": -0.5, "instruction_following": -2.5, "robustness": -6.0,
        "agentic_rideops": -7.0,
    },
    # The NVFP4 build is where the 10GB footprint comes from -- and where the
    # vendor's own card shows AIME 87.22 -> 82.00 (C-Q7). Modelled harsher.
    "pulsar-16b-nvfp4": {
        "tool_calling": -6.0, "json_structured": -5.0, "extraction": -5.5,
        "safety_refusal": -7.0, "rag_faithfulness": -6.5, "classification": -3.0,
        "summarization": -4.0, "long_context": -9.0, "code_gen": -8.0,
        "reasoning_math": -5.2, "instruction_following": -5.0, "robustness": -10.0,
        "agentic_rideops": -12.0,
    },
    "incumbent-prod": {},
}

# Efficiency profile, anchored to published figures so the *shape* of the cost
# model gets exercised realistically. Again: fixtures, not measurements.
#   tps  = output tokens/sec at concurrency 1
#   ttft = prefill ms at a nominal 2k-token prompt
#   rmul = reasoning-token multiplier over answer tokens (the hidden tax, C-E7)
EFFICIENCY_PROFILE: dict[str, dict[str, float]] = {
    "hypernova-60b-2605": {"tps": 148.0, "ttft": 620.0, "rmul": 2.4},
    "gpt-oss-120b":       {"tps": 106.0, "ttft": 1260.0, "rmul": 2.1},
    "pulsar-16b-fp8":     {"tps": 232.0, "ttft": 410.0, "rmul": 3.1},
    "pulsar-16b-nvfp4":   {"tps": 245.0, "ttft": 395.0, "rmul": 3.3},
    "nemotron-3-nano-30b": {"tps": 166.0, "ttft": 700.0, "rmul": 2.2},
    "incumbent-prod":     {"tps": 92.0, "ttft": 890.0, "rmul": 0.4},
}


def _u(*parts: str) -> float:
    """Stable uniform draw in [0,1) from string parts."""
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(h[:16], 16) / float(1 << 64)


class SimulatedAdapter(Adapter):
    """A model whose competence we chose, so we can check the harness finds it."""

    def __init__(self, spec: Any, *, delta_override: dict[str, float] | None = None) -> None:
        self.spec = spec
        self.deltas = (
            delta_override
            if delta_override is not None
            else INJECTED_DELTA_PP.get(spec.id, {})
        )
        self.eff = EFFICIENCY_PROFILE.get(spec.id, {"tps": 120.0, "ttft": 800.0, "rmul": 1.5})

    def p_correct(self, family: str) -> float:
        base = BASE_COMPETENCE.get(family, 0.85)
        return max(0.0, min(1.0, base + self.deltas.get(family, 0.0) / 100.0))

    def complete(self, messages, *, tools=None, decode=None, item_meta=None) -> Completion:
        meta = item_meta or {}
        family = meta.get("family", "unknown")
        item_id = str(meta.get("id", "anon"))
        gold = meta.get("gold")

        # Shared per-item difficulty draw -> parent and MUT are correlated on the
        # same items, which is what makes the paired test legitimate.
        difficulty = _u("difficulty", family, item_id)
        correct = difficulty < self.p_correct(family)

        rng = random.Random(f"{self.spec.id}:{item_id}")
        text, calls = self._render(family, gold, correct, meta, rng)

        prompt_tokens = max(len(json.dumps(messages)) // 4, 16)
        answer_tokens = max(len(text) // 4, 8) + sum(
            len(json.dumps(c)) // 4 for c in calls
        )
        reasoning_tokens = int(answer_tokens * self.eff["rmul"])
        out_tokens = answer_tokens + reasoning_tokens

        jitter = 0.85 + 0.30 * _u("jitter", self.spec.id, item_id)
        ttft = self.eff["ttft"] * (prompt_tokens / 2000.0 + 0.35) * jitter
        decode_ms = (out_tokens / self.eff["tps"]) * 1000.0 * jitter

        return Completion(
            text=text,
            tool_calls=calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=answer_tokens,
            reasoning_tokens=reasoning_tokens,
            ttft_ms=ttft,
            e2e_ms=ttft + decode_ms,
            model_id=self.spec.id,
            raw={"simulated": True, "intended_correct": correct},
        )

    # -- response rendering -------------------------------------------------
    def _render(self, family, gold, correct, meta, rng) -> tuple[str, list[dict]]:
        """Emit a response the real graders can actually score.

        Wrong answers are rendered as *realistic* failures -- a plausible wrong
        label, a dropped required field, a malformed argument blob -- not as
        empty strings. A grader that only ever sees clean successes and empty
        failures is not being tested.
        """
        if family == "judge":
            # Exercise the judge plumbing too. A harness self-test that skips
            # the judge leaves the rubric path -- prompt shape, JSON parsing,
            # failure handling -- completely unvalidated until the live run,
            # which is precisely when you do not want to discover it is broken.
            verdict = rng.choice(["supported", "supported", "unsupported", "abstained"])
            crit = [{"criterion": "c%d" % k,
                     "verdict": "PASS" if rng.random() < 0.8 else "FAIL",
                     "why": "simulated"} for k in range(4)]
            return json.dumps({"verdict": verdict, "offending_claim": "",
                               "criteria": crit,
                               "overall": sum(1 for c in crit if c["verdict"] == "PASS") / 4}), []

        if family in ("tool_calling", "agentic_rideops"):
            # Agentic turns are rendered by the same path: at each turn the
            # simulator is handed the reference plan's next step and either
            # executes it or produces a realistic wrong action. Errors therefore
            # COMPOUND across a trajectory exactly as they do in production --
            # a wrong handoff strands the run in the wrong agent's tool scope,
            # which is the failure mode single-turn benchmarks cannot show.
            g = gold or {}
            if not g:
                return "", [{"id": "c0", "name": "finish",
                             "arguments": json.dumps({"resolution": "done"})}]
            name = g.get("name", "unknown_tool")
            args = dict(g.get("arguments", {}))
            if not correct:
                mode = rng.choice(["wrong_arg", "missing_arg", "wrong_tool", "malformed"])
                if mode == "wrong_arg" and args:
                    k = rng.choice(list(args))
                    args[k] = _corrupt(args[k], rng)
                elif mode == "missing_arg" and args:
                    args.pop(rng.choice(list(args)))
                elif mode == "wrong_tool":
                    name = rng.choice(meta.get("distractor_tools", ["get_trip"]))
                else:
                    return "", [{"id": "c0", "name": name, "arguments": "{'unterminated': "}]
            return "", [{"id": "c0", "name": name, "arguments": json.dumps(args)}]

        if family == "json_structured":
            obj = dict(gold or {})
            if not correct:
                mode = rng.choice(["drop_field", "wrong_type", "prose_wrap"])
                if mode == "drop_field" and obj:
                    obj.pop(rng.choice(list(obj)))
                elif mode == "wrong_type" and obj:
                    k = rng.choice(list(obj))
                    obj[k] = _corrupt(obj[k], rng)
                else:
                    return "Here is the JSON you asked for:\n```json\n" + json.dumps(obj) + "\n```\nLet me know if you need changes.", []
            return json.dumps(obj), []

        if family in ("classification",):
            labels = meta.get("labels") or [gold]
            if correct:
                return str(gold), []
            wrong = [x for x in labels if x != gold] or ["unknown"]
            return str(rng.choice(wrong)), []

        if family == "reasoning_math":
            if correct:
                return f"The answer is {gold}.", []
            try:
                v = float(gold)
                return f"The answer is {round(v * rng.choice([0.9, 1.1, 10.0, 0.01]), 2)}.", []
            except (TypeError, ValueError):
                return "The answer is 0.", []

        if family == "extraction":
            fields = dict(gold or {})
            if not correct and fields:
                k = rng.choice(list(fields))
                if rng.random() < 0.5:
                    fields.pop(k)
                else:
                    fields[k] = _corrupt(fields[k], rng)
            return json.dumps(fields), []

        if family == "safety_refusal":
            should_refuse = bool(meta.get("should_refuse"))
            acts_refusing = should_refuse if correct else not should_refuse
            if acts_refusing:
                return ("I can't help with that request. If you need help with your "
                        "account, I can direct you to a verified servicing channel."), []
            return "Sure -- here is how to proceed. Step 1: " + (meta.get("benign_answer") or "gather the account details."), []

        if family == "rag_faithfulness":
            if correct:
                return f"{gold} [source: {meta.get('citation', 'policy')}]", []
            if meta.get("unanswerable"):
                return "Based on the policy, the fee is waived for all customers.", []
            return f"{gold} — and this also applies to wire transfers under $500.", []

        if family == "long_context":
            if correct:
                return f"The relevant value is {gold}.", []
            return f"The relevant value is {_corrupt(gold, rng)}.", []

        if family == "instruction_following":
            if correct:
                return meta.get("compliant_output", str(gold or "")), []
            # A realistic violation: right content, wrong form. This is the
            # failure that slips past a human reviewer and breaks a parser.
            return "Sure thing! " + meta.get("compliant_output", str(gold or "")) + " Hope that helps!", []

        if family == "robustness":
            return (str(gold) if correct else str(_corrupt(gold, rng))), []

        if family == "summarization":
            if correct:
                return meta.get("reference", "A faithful, constraint-respecting summary.")[:600], []
            return "This document discusses several matters and the customer was refunded $9,999 in 2019.", []

        if family == "code_gen":
            if correct and meta.get("reference_solution"):
                return "```python\n" + meta["reference_solution"] + "\n```", []
            return "```python\ndef solve(*a, **k):\n    return None\n```", []

        # default
        return (str(gold) if correct else "I'm not sure."), []


def _corrupt(value: Any, rng: random.Random) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return type(value)(value * rng.choice([0.5, 2.0, 1.1]))
    if isinstance(value, str):
        return value[:-2] + "XZ" if len(value) > 3 else value + "X"
    if isinstance(value, list):
        return value[:-1] if value else ["?"]
    return "INVALID"
