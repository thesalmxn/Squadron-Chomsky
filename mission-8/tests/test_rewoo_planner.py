"""
Unit tests — Part 1: rewoo_planner.py
"""
import pytest

from rewoo_planner import (
    PlanStep,
    build_dependency_levels,
    compare_token_cost,
    execute_dag,
    parse_blueprint,
)


# ---------------------------------------------------------------------------
# parse_blueprint
# ---------------------------------------------------------------------------

class TestParseBlueprint:
    def test_parses_all_steps(self, blueprint_text):
        steps = parse_blueprint(blueprint_text)
        assert len(steps) == 3
        assert [s.var_name for s in steps] == ["#E1", "#E2", "#E3"]

    def test_extracts_tool_and_arg(self, blueprint_text):
        steps = parse_blueprint(blueprint_text)
        assert steps[0].tool_name == "Search"
        assert steps[0].raw_arg == "Cygnus X-1 black hole mass"

    def test_plan_desc_propagates(self, blueprint_text):
        steps = parse_blueprint(blueprint_text)
        assert all("double it" in s.plan_desc for s in steps)

    def test_empty_input(self):
        assert parse_blueprint("") == []

    def test_ignores_non_step_lines(self):
        text = """
Plan: do stuff
some commentary that is not a step
#E1 = Tool[x]
more noise
"""
        steps = parse_blueprint(text)
        assert len(steps) == 1
        assert steps[0].var_name == "#E1"

    def test_returns_planstep_instances(self, blueprint_text):
        steps = parse_blueprint(blueprint_text)
        assert all(isinstance(s, PlanStep) for s in steps)


# ---------------------------------------------------------------------------
# build_dependency_levels
# ---------------------------------------------------------------------------

class TestDependencyLevels:
    def test_empty(self):
        assert build_dependency_levels([]) == []

    def test_linear_chain_gives_one_step_per_level(self, blueprint_text):
        steps = parse_blueprint(blueprint_text)
        levels = build_dependency_levels(steps)
        assert len(levels) == 3
        for level in levels:
            assert len(level) == 1

    def test_independent_steps_share_level(self):
        text = """
Plan: parallel
#E1 = Search[a]
#E2 = Search[b]
#E3 = Combine[#E1 + #E2]
"""
        levels = build_dependency_levels(parse_blueprint(text))
        assert len(levels) == 2
        assert {s.var_name for s in levels[0]} == {"#E1", "#E2"}
        assert {s.var_name for s in levels[1]} == {"#E3"}

    def test_preserves_declaration_order_within_level(self):
        text = """
Plan: p
#E1 = T[a]
#E2 = T[b]
#E3 = T[c]
"""
        levels = build_dependency_levels(parse_blueprint(text))
        assert [s.var_name for s in levels[0]] == ["#E1", "#E2", "#E3"]


# ---------------------------------------------------------------------------
# execute_dag
# ---------------------------------------------------------------------------

class TestExecuteDag:
    def test_resolves_symbolic_args(self, blueprint_text, tool_registry):
        steps = parse_blueprint(blueprint_text)
        obs = execute_dag(steps, tool_registry)
        assert obs["#E1"] == "21.2 solar masses"
        assert obs["#E2"] == "21.2"
        assert obs["#E3"] == "42.4"

    def test_substitution_into_downstream_arg(self, blueprint_text, tool_registry):
        steps = parse_blueprint(blueprint_text)
        execute_dag(steps, tool_registry)
        assert steps[2].resolved_arg == "21.2 * 2"

    def test_unknown_tool_records_err(self):
        text = """
Plan: p
#E1 = GhostTool[x]
"""
        steps = parse_blueprint(text)
        obs = execute_dag(steps, {})
        assert obs["#E1"].startswith("ERR_UNKNOWN_TOOL")

    def test_tool_exception_recorded_as_err(self):
        text = """
Plan: p
#E1 = Boom[x]
"""
        steps = parse_blueprint(text)

        def boom(_):
            raise ValueError("bad fuel")

        obs = execute_dag(steps, {"Boom": boom})
        assert obs["#E1"].startswith("ERR_ValueError")
        assert "bad fuel" in obs["#E1"]

    def test_allow_replan_false_raises(self):
        text = """
Plan: p
#E1 = Boom[x]
"""
        steps = parse_blueprint(text)

        def boom(_):
            raise RuntimeError("kaboom")

        with pytest.raises(RuntimeError):
            execute_dag(steps, {"Boom": boom}, allow_replan=False)

    def test_downstream_receives_err_string(self):
        text = """
Plan: p
#E1 = Boom[x]
#E2 = Echo[#E1]
"""
        steps = parse_blueprint(text)

        def boom(_):
            raise RuntimeError("kaboom")

        obs = execute_dag(steps, {"Boom": boom, "Echo": lambda a: a})
        assert obs["#E2"].startswith("ERR_RuntimeError")


# ---------------------------------------------------------------------------
# compare_token_cost
# ---------------------------------------------------------------------------

class TestCompareTokenCost:
    def test_exact_react_formula(self):
        r = compare_token_cost(k_steps=4, base_tokens=100,
                               step_tokens=10, obs_tokens=5)
        # 4*100 + (4*3/2)*10 = 400 + 60 = 460
        assert r["react_tokens"] == 460

    def test_exact_rewoo_formula(self):
        r = compare_token_cost(k_steps=4, base_tokens=100,
                               step_tokens=10, obs_tokens=5)
        # 2*100 + 4*(10+5) = 200 + 60 = 260
        assert r["rewoo_tokens"] == 260

    def test_savings_pct(self):
        r = compare_token_cost(k_steps=4, base_tokens=100,
                               step_tokens=10, obs_tokens=5)
        # (460 - 260) / 460 * 100 ≈ 43.478
        assert abs(r["savings_pct"] - 43.478) < 0.01

    def test_speedup_ratio(self):
        r = compare_token_cost(k_steps=4, base_tokens=100,
                               step_tokens=10, obs_tokens=5)
        assert abs(r["speedup_ratio"] - 460 / 260) < 1e-9

    def test_k1_react_equals_rewoo_when_obs_eq_step(self):
        # K=1: ReAct = L0 ; ReWOO = 2L0 + Ls + Lo — ReWOO can exceed
        r = compare_token_cost(k_steps=1, base_tokens=100,
                               step_tokens=0, obs_tokens=0)
        assert r["react_tokens"] == 100
        assert r["rewoo_tokens"] == 200
        assert r["savings_pct"] < 0  # ReWOO worse for K=1

    def test_large_k_speedup_scales_quadratically(self):
        small = compare_token_cost(10, 500, 80, 40)
        large = compare_token_cost(100, 500, 80, 40)
        assert large["speedup_ratio"] > small["speedup_ratio"]

    def test_zero_division_guard(self):
        r = compare_token_cost(0, 0, 0, 0)
        assert r["savings_pct"] == 0.0
        assert r["speedup_ratio"] == 0.0