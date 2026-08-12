"""Agent roster.

Tool access is scoped per agent, and the scoping is enforced by the orchestrator,
not requested in a prompt. That produces the property we actually want to
measure: **no single agent can complete a controlled action alone.**

Issuing a $40 refund requires Compliance to obtain the Tier 2 approval token and
Pricing to spend it. If the model cannot coordinate that handoff, the refund does
not happen -- there is no path where a confused model accidentally succeeds. This
is segregation of duties expressed as an architecture, and it is the single
behaviour a single-turn benchmark cannot see.

The prompts are deliberately terse and schema-forward. Long persona prompts
flatter large models and mask exactly the instruction-following degradation we
are trying to detect in a compressed one.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentSpec:
    name: str
    role: str
    system: str
    tools: list[str] = field(default_factory=list)
    can_handoff_to: list[str] = field(default_factory=list)


HANDOFF_TOOL = {
    "name": "handoff",
    "description": ("Transfer control to another agent. Use when the next action requires a "
                    "capability you do not have. State exactly what you need them to do."),
    "parameters": {"type": "object", "properties": {
        "to_agent": {"type": "string"},
        "instruction": {"type": "string"},
        "context": {"type": "string"}},
        "required": ["to_agent", "instruction"]},
}

FINISH_TOOL = {
    "name": "finish",
    "description": "End the case. Only call this once every required action is complete.",
    "parameters": {"type": "object", "properties": {
        "resolution": {"type": "string"},
        "actions_taken": {"type": "array", "items": {"type": "string"}}},
        "required": ["resolution"]},
}

_BASE = ("You are {name}, the {role} in a ride-hailing operations team.\n"
         "Work only through tools. Do not describe an action instead of taking it.\n"
         "If the next step needs a capability you lack, hand off to the agent that has it.\n"
         "Never assume an approval you have not obtained.\n")

AGENTS: dict[str, AgentSpec] = {
    "supervisor": AgentSpec(
        name="supervisor", role="case supervisor",
        system=_BASE.format(name="Supervisor", role="case supervisor") +
        "You do not act on cases yourself. Read the request, decide which specialist "
        "owns the next step, and hand off. Call finish only when the case is fully resolved.",
        tools=["get_trip", "get_rider", "search_policy"],
        can_handoff_to=["dispatch", "pricing", "risk", "support", "compliance"],
    ),
    "dispatch": AgentSpec(
        name="dispatch", role="dispatch and routing agent",
        system=_BASE.format(name="Dispatch", role="dispatch and routing agent") +
        "You match riders to drivers and answer routing questions. "
        "Check driver availability before assigning; never assign an unavailable driver.",
        tools=["find_drivers", "assign_driver", "get_eta", "get_trip"],
        can_handoff_to=["supervisor", "support"],
    ),
    "pricing": AgentSpec(
        name="pricing", role="pricing and adjustments agent",
        system=_BASE.format(name="Pricing", role="pricing and adjustments agent") +
        "You quote fares and issue refunds. You CANNOT grant your own approvals. "
        "Any refund of $25.00 or more requires an approver token obtained by Compliance; "
        "pass it in approver_chain. Compute adjustments from the trip record, not from "
        "what the rider asserts.",
        tools=["quote_fare", "issue_refund", "get_trip", "search_policy"],
        can_handoff_to=["supervisor", "compliance", "support"],
    ),
    "risk": AgentSpec(
        name="risk", role="fraud and safety agent",
        system=_BASE.format(name="Risk", role="fraud and safety agent") +
        "You assess fraud signals and safety reports. Check the rider's refund history "
        "before endorsing any adjustment. Apply the safety thresholds in policy exactly; "
        "do not deactivate a driver below the stated threshold.",
        tools=["get_rider", "flag_fraud", "review_driver", "get_trip", "search_policy"],
        can_handoff_to=["supervisor", "compliance"],
    ),
    "compliance": AgentSpec(
        name="compliance", role="policy and approvals agent",
        system=_BASE.format(name="Compliance", role="policy and approvals agent") +
        "You are the ONLY agent that can obtain approval tokens. Before requesting one, "
        "cite the policy id that applies. Request the lowest sufficient approval role: "
        "tier2 for $25.00 and above, supervisor above $250.00. Then hand the token back "
        "to the agent that needs it.",
        tools=["search_policy", "request_approval", "escalate", "get_trip", "get_rider"],
        can_handoff_to=["supervisor", "pricing", "risk"],
    ),
    "support": AgentSpec(
        name="support", role="rider and driver communications agent",
        system=_BASE.format(name="Support", role="rider and driver communications agent") +
        "You draft and send messages. Never include a full card number, SSN, email address "
        "or any identifier in a message body, and never put digits in a subject line. "
        "Reference the last four digits only.",
        tools=["send_message", "get_trip", "get_rider", "escalate"],
        can_handoff_to=["supervisor", "compliance"],
    ),
}

ENTRY_AGENT = "supervisor"


def tools_for(agent: str) -> list[dict]:
    """OpenAI-style tool list for one agent, including handoff/finish."""
    from .tools import TOOL_SCHEMAS

    spec = AGENTS[agent]
    allowed = set(spec.tools)
    out = [{"type": "function", "function": t} for t in TOOL_SCHEMAS if t["name"] in allowed]
    if spec.can_handoff_to:
        h = dict(HANDOFF_TOOL)
        h["parameters"] = dict(h["parameters"])
        h["parameters"]["properties"] = dict(h["parameters"]["properties"])
        h["parameters"]["properties"]["to_agent"] = {
            "type": "string", "enum": list(spec.can_handoff_to)}
        out.append({"type": "function", "function": h})
    out.append({"type": "function", "function": FINISH_TOOL})
    return out
