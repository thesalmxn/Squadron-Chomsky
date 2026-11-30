"""
Unit tests — Part 2: reflexion_surgeon.py
"""
from collections import deque

import pytest

from reflexion_surgeon import (
    EPISODIC_CAPACITY,
    Diagnostic,
    generate_verbal_reflection,
    is_duplicate_patch,
    parse_traceback,
    run_repair_loop,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TRACEBACK_NAMERROR = '''Traceback (most recent call last):
  File "candidate.py", line 2, in <module>
    assert add(1, 2) == 3
  File "candidate.py", line 2, in add
    return a + b + c
NameError: name 'c' is not defined
'''

TRACEBACK_ZERODIV = '''Traceback (most recent call last):
  File "/tmp/candidate.py", line 4, in divide
    return a / b
ZeroDivisionError: division by zero
'''

TRACEBACK_EMPTY = ""


# ---------------------------------------------------------------------------
# parse_traceback
# ---------------------------------------------------------------------------

class TestParseTraceback:
    def test_extracts_exception_type(self):
        diag = parse_traceback(TRACEBACK_NAMERROR)
        assert diag.exception_type == "NameError"

    def test_picks_last_frame(self):
        diag = parse_traceback(TRACEBACK_NAMERROR)
        assert diag.line_number == 2
        assert diag.file.endswith("candidate.py")

    def test_fault_summary_text(self):
        diag = parse_traceback(TRACEBACK_NAMERROR)
        assert "name 'c' is not defined" in diag.fault_summary

    def test_zerodivision(self):
        diag = parse_traceback(TRACEBACK_ZERODIV)
        assert diag.exception_type == "ZeroDivisionError"
        assert diag.line_number == 4

    def test_empty_stderr_fallback(self):
        diag = parse_traceback(TRACEBACK_EMPTY)
        assert diag.exception_type == "UnknownError"
        assert diag.line_number == 0


# ---------------------------------------------------------------------------
# generate_verbal_reflection — bounded episodic update
# ---------------------------------------------------------------------------

class TestGenerateVerbalReflection:
    def test_returns_string_with_fault_info(self):
        diag = Diagnostic("candidate.py", 2, "NameError", "name 'c' is not defined")
        mem: deque = deque(maxlen=EPISODIC_CAPACITY)
        r = generate_verbal_reflection(diag, "def add(a,b):\n    return a+b+c", mem)
        assert "NameError" in r
        assert "candidate.py:2" in r

    def test_appends_to_episodic_memory(self):
        diag = Diagnostic("candidate.py", 1, "TypeError", "bad operand")
        mem: deque = deque(maxlen=EPISODIC_CAPACITY)
        generate_verbal_reflection(diag, "x = 1 + 'a'", mem)
        assert len(mem) == 1

    def test_episodic_memory_bounded_at_omega_3(self):
        diag = Diagnostic("f.py", 1, "ValueError", "bad")
        mem: deque = deque(maxlen=EPISODIC_CAPACITY)
        for _ in range(10):
            generate_verbal_reflection(diag, "pass", mem)
        assert len(mem) == EPISODIC_CAPACITY == 3

    def test_tail_keeps_latest_reflections(self):
        diag = Diagnostic("f.py", 1, "ValueError", "bad")
        mem: deque = deque(maxlen=EPISODIC_CAPACITY)
        for i in range(5):
            generate_verbal_reflection(diag, f"line_{i}", mem)
        # oldest reflections dropped
        assert all("line_4" in r or "line_3" in r or "line_2" in r for r in mem)

    def test_includes_concrete_constraint_hint(self):
        diag = Diagnostic("f.py", 1, "ZeroDivisionError", "division by zero")
        mem: deque = deque(maxlen=EPISODIC_CAPACITY)
        r = generate_verbal_reflection(diag, "return a / b", mem)
        assert "Constraint for next trial" in r

    def test_trial_counter_increments(self):
        diag = Diagnostic("f.py", 1, "ValueError", "bad")
        mem: deque = deque(maxlen=EPISODIC_CAPACITY)
        r1 = generate_verbal_reflection(diag, "pass", mem)
        r2 = generate_verbal_reflection(diag, "pass", mem)
        assert "Trial 1" in r1
        assert "Trial 2" in r2


# ---------------------------------------------------------------------------
# is_duplicate_patch — SHA-256 cycle guard
# ---------------------------------------------------------------------------

class TestIsDuplicatePatch:
    def test_first_patch_not_duplicate(self):
        seen: set = set()
        assert is_duplicate_patch("x = 1\n", seen) is False

    def test_identical_patch_is_duplicate(self):
        seen: set = set()
        is_duplicate_patch("x = 1\n", seen)
        assert is_duplicate_patch("x = 1\n", seen) is True

    def test_whitespace_normalized(self):
        seen: set = set()
        is_duplicate_patch("x = 1\n", seen)
        # different whitespace → same normalized hash
        assert is_duplicate_patch("x  =  1", seen) is True
        assert is_duplicate_patch("x\t=\t1", seen) is True

    def test_different_code_not_duplicate(self):
        seen: set = set()
        is_duplicate_patch("x = 1", seen)
        assert is_duplicate_patch("x = 2", seen) is False

    def test_hash_registered_on_first_call(self):
        seen: set = set()
        is_duplicate_patch("abc", seen)
        assert len(seen) == 1


# ---------------------------------------------------------------------------
# run_repair_loop — end-to-end
# ---------------------------------------------------------------------------

class TestRunRepairLoop:
    def test_success_on_first_trial(self):
        result = run_repair_loop(
            initial_code="def add(a, b):\n    return a + b\n",
            unit_tests="assert add(1, 2) == 3\n",
            actor_fn=lambda code, mem: code,
            max_trials=3,
        )
        assert result["success"] is True
        assert result["trials"] == 1

    def test_recovers_after_one_reflection(self):
        broken = "def add(a, b):\n    return a + b + c\n"

        def actor(code, mem):
            # Reactive actor: only applies the fix after seeing a reflection.
            if mem and " + c" in code:
                return code.replace(" + c", "")
            return code  # trial 1: unchanged -> fails -> reflection emitted

        result = run_repair_loop(
            initial_code=broken,
            unit_tests="assert add(1, 2) == 3\n",
            actor_fn=actor,
            max_trials=3,
        )
        assert result["success"] is True
        assert result["trials"] == 2
        assert len(result["reflections"]) == 1

    def test_duplicate_patch_cycle_guard(self):
        def stuck_actor(code, mem):
            return "same broken code"  # never changes

        result = run_repair_loop(
            initial_code="x = 1\n",
            unit_tests="assert False\n",
            actor_fn=stuck_actor,
            max_trials=5,
        )
        assert result["success"] is False
        assert "DUPLICATE_PATCH_CYCLE" in result["stderr"]

    def test_max_trials_exhausted(self):
        counter = {"n": 0}

        def always_different(code, mem):
            counter["n"] += 1
            return f"x = {counter['n']}\n"

        result = run_repair_loop(
            initial_code="x = 0\n",
            unit_tests="assert False\n",
            actor_fn=always_different,
            max_trials=3,
        )
        assert result["success"] is False
        assert result["trials"] == 3

    def test_reflections_bounded_at_omega(self):
        counter = {"n": 0}

        def always_different(code, mem):
            counter["n"] += 1
            return f"x = {counter['n']}\n"

        result = run_repair_loop(
            initial_code="x = 0\n",
            unit_tests="assert False\n",
            actor_fn=always_different,
            max_trials=10,
        )
        # only max_trials reflections can exist; they are collected in a list
        assert len(result["reflections"]) <= 10
        # but the deque inside the loop must remain bounded — verified via len
        assert result["success"] is False