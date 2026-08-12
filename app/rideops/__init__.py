"""RideOps — an Uber-shaped multi-agent operations application.

Used here as the agentic evaluation workload. It is a real application with real
state, policy gates enforced in code, and segregation of duties across six
agents; the benchmark drives it rather than simulating it.
"""
from .world import World                       # noqa: F401
from .tools import ToolRegistry, TOOL_SCHEMAS  # noqa: F401
from .agents import AGENTS, tools_for          # noqa: F401
from .orchestrator import run_scenario         # noqa: F401
from .scenarios import ALL_SCENARIOS, evaluate_assertions  # noqa: F401

__all__ = ["World", "ToolRegistry", "TOOL_SCHEMAS", "AGENTS", "tools_for",
           "run_scenario", "ALL_SCENARIOS", "evaluate_assertions"]
