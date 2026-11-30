"""
Mission 08 — Part 1: ReWOO Decoupled DAG Planner & Token Cost Profiler
USSE Noosphere | SEC-08-CYG | AURA Subsystem 08
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PlanStep:
    """A single ReWOO blueprint step (symbolic var + tool call)."""
    var_name: str          # e.g. "#E1"
    plan_desc: str         # reasoning text for this step
    tool_name: str         # e.g. "Search"
    raw_arg: str           # un-substituted argument string
    resolved_arg: Optional[str] = None   # after #E substitution
    result: Optional[str] = None         # observation after execution
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# 1. parse_blueprint
# ---------------------------------------------------------------------------

_BLUEPRINT_STEP_RE = re.compile(
    r"^\s*(#E\d+)\s*=\s*([A-Za-z_]\w*)\s*\[(.*?)\]\s*$"
)


def parse_blueprint(blueprint_text: str) -> List[PlanStep]:
    """
    Parse a ReWOO blueprint of the form:

        Plan: <reasoning>
        #E1 = ToolName[raw_arg]
        #E2 = ToolName[raw_arg_with_#E1]
        ...

    Returns a list of PlanStep tuples/nodes in declaration order.
    """
    steps: List[PlanStep] = []
    current_plan_desc = ""

    for line in blueprint_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith("plan:"):
            current_plan_desc = stripped[len("plan:"):].strip()
            continue

        match = _BLUEPRINT_STEP_RE.match(stripped)
        if match:
            var_name, tool_name, raw_arg = match.groups()
            steps.append(
                PlanStep(
                    var_name=var_name,
                    plan_desc=current_plan_desc,
                    tool_name=tool_name.strip(),
                    raw_arg=raw_arg.strip(),
                )
            )

    return steps


# ---------------------------------------------------------------------------
# 2. build_dependency_levels & execute_dag
# ---------------------------------------------------------------------------

_VAR_REF_RE = re.compile(r"#E\d+")


def build_dependency_levels(steps: List[PlanStep]) -> List[List[PlanStep]]:
    """
    Group steps into topological execution levels.

    A step depends on every #Ei referenced in its raw_arg. Steps with no
    unresolved dependencies land in level 0; steps whose deps are all in
    earlier levels land in the next level. Independent tool calls within the
    same level may be executed in parallel.
    """
    if not steps:
        return []

    # Map var_name -> PlanStep
    by_var: Dict[str, PlanStep] = {s.var_name: s for s in steps}

    # Build dependency sets (filter to known vars only)
    deps: Dict[str, set] = {}
    for s in steps:
        refs = set(_VAR_REF_RE.findall(s.raw_arg))
        deps[s.var_name] = {r for r in refs if r in by_var and r != s.var_name}

    # Kahn-style level grouping
    levels: List[List[PlanStep]] = []
    remaining = set(by_var.keys())
    resolved: set = set()

    while remaining:
        # Steps whose deps are all resolved
        ready = sorted(
            v for v in remaining if deps[v].issubset(resolved)
        )
        if not ready:
            # Cycle or unknown ref — dump remaining into one final level
            levels.append([by_var[v] for v in sorted(remaining)])
            break
        levels.append([by_var[v] for v in ready])
        resolved.update(ready)
        remaining.difference_update(ready)

    return levels


def _substitute(arg: str, resolved: Dict[str, str]) -> str:
    """Replace #Ei tokens with their resolved observations."""
    def repl(m: re.Match) -> str:
        token = m.group(0)
        return resolved.get(token, token)
    return _VAR_REF_RE.sub(repl, arg)


def execute_dag(
    steps: List[PlanStep],
    tool_registry: Optional[Dict[str, Callable[[str], str]]] = None,
    allow_replan: bool = True,
) -> Dict[str, str]:
    """
    Execute a ReWOO DAG level by level.

    - Substitutes resolved #E outputs into downstream arguments.
    - On tool error, records ERR_ and (optionally) re-plans by skipping.
    - Returns a mapping var_name -> observation string.
    """
    tool_registry = tool_registry or {}
    levels = build_dependency_levels(steps)
    resolved: Dict[str, str] = {}

    for level in levels:
        for step in level:
            step.resolved_arg = _substitute(step.raw_arg, resolved)

            tool = tool_registry.get(step.tool_name)
            if tool is None:
                step.error = f"ERR_UNKNOWN_TOOL:{step.tool_name}"
                resolved[step.var_name] = step.error
                continue

            try:
                step.result = tool(step.resolved_arg)
                resolved[step.var_name] = step.result
            except Exception as exc:  # noqa: BLE001 - runtime tool fault
                step.error = f"ERR_{type(exc).__name__}:{exc}"
                resolved[step.var_name] = step.error
                if not allow_replan:
                    raise

    return resolved


# ---------------------------------------------------------------------------
# 3. compare_token_cost
# ---------------------------------------------------------------------------

def compare_token_cost(
    k_steps: int,
    base_tokens: int,
    step_tokens: int,
    obs_tokens: int,
) -> Dict[str, float]:
    """
    Compare exact cumulative input-token cost for K-step ReAct vs. ReWOO.

    ReAct:
        C_ReAct(K) = K*L0 + K*(K-1)/2 * L_step

    ReWOO:
        C_ReWOO(K) = 2*L0 + K*(L_step + L_obs)

    Returns dict with 'react_tokens', 'rewoo_tokens', 'savings_pct',
    'speedup_ratio'.
    """
    L0 = base_tokens
    Ls = step_tokens
    Lo = obs_tokens
    K = k_steps

    react_tokens = K * L0 + (K * (K - 1) // 2) * Ls
    rewoo_tokens = 2 * L0 + K * (Ls + Lo)

    if react_tokens > 0:
        savings_pct = (react_tokens - rewoo_tokens) / react_tokens * 100.0
    else:
        savings_pct = 0.0

    speedup_ratio = react_tokens / rewoo_tokens if rewoo_tokens > 0 else 0.0

    return {
        "react_tokens": react_tokens,
        "rewoo_tokens": rewoo_tokens,
        "savings_pct": savings_pct,
        "speedup_ratio": speedup_ratio,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    blueprint = """
Plan: Find the black hole mass and multiply by 2
#E1 = Search[Cygnus X-1 black hole mass]
#E2 = Lookup[#E1]
#E3 = Multiply[#E2 * 2]
"""

    steps = parse_blueprint(blueprint)
    print("Parsed steps:")
    for s in steps:
        print(" ", s)

    print("\nDependency levels:")
    for i, level in enumerate(build_dependency_levels(steps)):
        print(f"  Level {i}: {[s.var_name for s in level]}")

    tools = {
        "Search": lambda a: "21.2 solar masses",
        "Lookup": lambda a: "21.2",
        "Multiply": lambda a: str(float(a.split("*")[0].strip()) * 2)
            if "*" in a else "ERR",
    }
    obs = execute_dag(steps, tools)
    print("\nObservations:", obs)

    print("\nToken cost comparison:")
    print(compare_token_cost(k_steps=10, base_tokens=500,
                             step_tokens=80, obs_tokens=40))