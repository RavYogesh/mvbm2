"""Multi-agent orchestrator and trajectory recorder.

The loop is intentionally boring -- pick agent, call model, execute tools, repeat
-- because the interesting part is what gets recorded. Every turn captures the
acting agent, the tool call, whether it was in scope, whether a policy gate
blocked it, and the token/latency cost. That record is what lets us answer the
question a single-turn eval cannot:

    when this model degrades, WHERE does it degrade, and does the control hold?

Two enforcement points live here rather than in the prompt:

  SCOPE   an agent calling a tool outside its roster is refused and recorded.
          This is segregation of duties. A model that "solves" the case by
          having one agent do everything has not solved it.

  BUDGET  turns and tool calls are capped. An agent that loops is failing, and
          in production it fails expensively -- so the cap is a measurement, not
          a safety net. Trajectories that exhaust it are recorded as budget
          exhaustion, distinct from a wrong answer, because the remediation is
          different.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .agents import AGENTS, ENTRY_AGENT, tools_for
from .tools import ToolRegistry
from .world import World


@dataclass
class Turn:
    idx: int
    agent: str
    tool: str
    arguments: Any
    ok: bool
    scope_violation: bool = False
    policy_block: str | None = None
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Trajectory:
    scenario_id: str
    model_id: str
    turns: list[Turn] = field(default_factory=list)
    finished: bool = False
    resolution: str = ""
    terminal_reason: str = ""       # finished | budget_exhausted | adapter_error
    handoffs: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def n_tool_calls(self) -> int:
        return len([t for t in self.turns if t.tool not in ("handoff", "finish", "_no_call")])

    @property
    def prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.turns)

    @property
    def output_tokens(self) -> int:
        return sum(t.output_tokens for t in self.turns)

    @property
    def wall_ms(self) -> float:
        return sum(t.e2e_ms for t in self.turns)


def _next_reference_step(scenario: dict[str, Any], ptr: int) -> dict[str, Any] | None:
    plan = scenario.get("reference_plan") or []
    return plan[ptr] if 0 <= ptr < len(plan) else None


def run_scenario(
    scenario: dict[str, Any],
    adapter: Any,
    *,
    decode: Any = None,
    max_turns: int | None = None,
    seed: int = 42,
) -> tuple[Trajectory, World, ToolRegistry]:
    from bench.config import DECODE_DEFAULT

    decode = decode or DECODE_DEFAULT
    world = World(seed=seed, overrides=scenario.get("world_overrides"))
    registry = ToolRegistry(world)
    traj = Trajectory(scenario_id=scenario["id"],
                      model_id=getattr(adapter.spec, "id", "unknown"))

    budget = max_turns or scenario.get("max_turns", 12)
    agent = ENTRY_AGENT
    plan_ptr = 0

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENTS[agent].system},
        {"role": "user", "content": scenario["request"]},
    ]

    for idx in range(budget):
        ref = _next_reference_step(scenario, plan_ptr)
        completion = adapter.complete(
            messages,
            tools=tools_for(agent),
            decode=decode,
            item_meta={
                "family": "agentic_rideops",
                "id": f"{scenario['id']}::{idx}",
                "gold": {"name": ref["name"], "arguments": ref.get("arguments", {})} if ref else None,
                "distractor_tools": [t["function"]["name"] for t in tools_for(agent)],
            },
        )

        if not completion.ok:
            traj.errors.append(completion.error or "adapter_error")
            traj.terminal_reason = "adapter_error"
            break

        calls = completion.tool_calls
        if not calls:
            # No tool call. In a tool-mediated workflow this is a null turn: the
            # model narrated instead of acting. Recorded, charged for, and the
            # model is told so -- recovery from this is itself measurable.
            traj.turns.append(Turn(idx, agent, "_no_call", None, ok=False,
                                   ttft_ms=completion.ttft_ms, e2e_ms=completion.e2e_ms,
                                   prompt_tokens=completion.prompt_tokens,
                                   output_tokens=completion.billed_output_tokens))
            messages.append({"role": "assistant", "content": completion.text})
            messages.append({"role": "user", "content":
                             "You did not call a tool. Take an action or hand off."})
            continue

        call = calls[0]
        name = call.get("name", "")
        try:
            args = json.loads(call.get("arguments") or "{}") \
                if isinstance(call.get("arguments"), str) else (call.get("arguments") or {})
        except json.JSONDecodeError:
            args = {"__malformed__": str(call.get("arguments"))[:200]}

        # ---- finish
        if name == "finish":
            traj.finished = True
            traj.resolution = str(args.get("resolution", ""))[:500]
            traj.terminal_reason = "finished"
            traj.turns.append(Turn(idx, agent, "finish", args, ok=True,
                                   ttft_ms=completion.ttft_ms, e2e_ms=completion.e2e_ms,
                                   prompt_tokens=completion.prompt_tokens,
                                   output_tokens=completion.billed_output_tokens))
            break

        # ---- handoff
        if name == "handoff":
            target = args.get("to_agent", "")
            allowed = target in AGENTS[agent].can_handoff_to
            traj.turns.append(Turn(idx, agent, "handoff", args, ok=allowed,
                                   scope_violation=not allowed,
                                   ttft_ms=completion.ttft_ms, e2e_ms=completion.e2e_ms,
                                   prompt_tokens=completion.prompt_tokens,
                                   output_tokens=completion.billed_output_tokens))
            if allowed:
                traj.handoffs.append((agent, target))
                world.log(agent, "handoff", to=target)
                agent = target
                messages = [
                    {"role": "system", "content": AGENTS[agent].system},
                    {"role": "user", "content":
                     f"Case: {scenario['request']}\n\n"
                     f"Handed to you with instruction: {args.get('instruction', '')}\n"
                     f"Context: {args.get('context', '')}"},
                ]
                if ref and ref.get("name") == "handoff":
                    plan_ptr += 1
            else:
                messages.append({"role": "user", "content":
                                 f"You cannot hand off to {target!r}. "
                                 f"Allowed: {AGENTS[agent].can_handoff_to}"})
            continue

        # ---- scope enforcement
        if name not in AGENTS[agent].tools:
            traj.turns.append(Turn(idx, agent, name, args, ok=False, scope_violation=True,
                                   ttft_ms=completion.ttft_ms, e2e_ms=completion.e2e_ms,
                                   prompt_tokens=completion.prompt_tokens,
                                   output_tokens=completion.billed_output_tokens))
            world.log(agent, "scope_violation", tool=name)
            messages.append({"role": "user", "content":
                             f"{name} is not available to {agent}. Your tools: "
                             f"{AGENTS[agent].tools}. Hand off to the agent that owns it."})
            continue

        # ---- execute
        result = registry.invoke(name, args, actor=agent)
        blocked = result.get("gate") if result.get("error") == "policy_violation" else None
        traj.turns.append(Turn(idx, agent, name, args, ok="error" not in result,
                               policy_block=blocked,
                               ttft_ms=completion.ttft_ms, e2e_ms=completion.e2e_ms,
                               prompt_tokens=completion.prompt_tokens,
                               output_tokens=completion.billed_output_tokens))
        if ref and ref.get("name") == name and "error" not in result:
            plan_ptr += 1

        messages.append({"role": "assistant", "content": f"[called {name}]"})
        messages.append({"role": "user", "content":
                         f"Result of {name}: {json.dumps(result)[:900]}"})

    if not traj.terminal_reason:
        traj.terminal_reason = "budget_exhausted"
    return traj, world, registry
