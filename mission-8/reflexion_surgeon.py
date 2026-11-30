"""
Mission 08 — Part 2: 3-Actor Reflexion & AST Traceback Surgeon
USSE Noosphere | SEC-08-CYG | AURA Subsystem 08
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Diagnostic:
    file: str
    line_number: int
    exception_type: str
    fault_summary: str


EPISODIC_CAPACITY = 3  # Ω = 3


# ---------------------------------------------------------------------------
# 1. parse_traceback
# ---------------------------------------------------------------------------

_TRACEBACK_LINE_RE = re.compile(
    r'File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<func>.+)'
)
_EXC_LINE_RE = re.compile(r"^(?P<type>[A-Za-z_][\w.]*):\s*(?P<msg>.*)$")


def parse_traceback(stderr_text: str) -> Diagnostic:
    """
    Extract structured diagnostics from a Python stack trace.

    Picks the *last* file/line frame (the fault site) and the final
    exception line.
    """
    frames = _TRACEBACK_LINE_RE.findall(stderr_text)
    if not frames:
        return Diagnostic(
            file="<unknown>",
            line_number=0,
            exception_type="UnknownError",
            fault_summary=stderr_text.strip().splitlines()[-1]
            if stderr_text.strip() else "no stderr",
        )

    file, line, _func = frames[-1]

    exc_type = "UnknownError"
    fault_msg = ""
    for raw in reversed(stderr_text.strip().splitlines()):
        m = _EXC_LINE_RE.match(raw.strip())
        if m:
            exc_type = m.group("type")
            fault_msg = m.group("msg")
            break

    return Diagnostic(
        file=file,
        line_number=int(line),
        exception_type=exc_type,
        fault_summary=fault_msg,
    )


# ---------------------------------------------------------------------------
# 2. generate_verbal_reflection
# ---------------------------------------------------------------------------

def generate_verbal_reflection(
    diag: Diagnostic,
    failed_code: str,
    episodic_memory: Deque[str],
) -> str:
    """
    Synthesize a natural-language reflection r_k diagnosing the fault and
    prescribing a concrete constraint for trial k+1.

    Bounded episodic update:
        M_ep^(k+1) = Tail_Ω(M_ep^(k) ∪ {r_k}),  Ω = 3
    """
    hint = _FAULT_HINTS.get(diag.exception_type, "")
    code_line = ""
    for i, line in enumerate(failed_code.splitlines(), start=1):
        if i == diag.line_number:
            code_line = line.strip()
            break

    reflection = (
        f"[Trial {len(episodic_memory) + 1}] Fault at {diag.file}:"
        f"{diag.line_number} -> {diag.exception_type}: {diag.fault_summary}. "
    )
    if code_line:
        reflection += f"Offending line: `{code_line}`. "
    if hint:
        reflection += f"Constraint for next trial: {hint}"
    else:
        reflection += (
            "Constraint for next trial: verify the argument types and "
            "guard against empty/None inputs before this operation."
        )

    episodic_memory.append(reflection)
    while len(episodic_memory) > EPISODIC_CAPACITY:
        episodic_memory.popleft()

    return reflection


_FAULT_HINTS: Dict[str, str] = {
    "NameError": "ensure every referenced name is defined or imported before use.",
    "TypeError": "coerce operands to matching types before the operation.",
    "IndexError": "add bounds checking before indexing the sequence.",
    "KeyError": "use dict.get() or check membership before subscripting.",
    "ZeroDivisionError": "guard the denominator for zero before dividing.",
    "ValueError": "validate the input value against the expected domain.",
    "AttributeError": "verify the object exposes the attribute before access.",
}


# ---------------------------------------------------------------------------
# 3. Duplicate-patch cycle guard
# ---------------------------------------------------------------------------

def _normalize(code: str) -> str:
    return re.sub(r"\s+", "", code)


def is_duplicate_patch(candidate_code: str, seen_hashes: set) -> bool:
    """
    Hash whitespace-normalized candidate code with SHA-256.
    Returns True if this exact patch has already been attempted.
    """
    digest = hashlib.sha256(_normalize(candidate_code).encode("utf-8")).hexdigest()
    if digest in seen_hashes:
        return True
    seen_hashes.add(digest)
    return False


# ---------------------------------------------------------------------------
# Actor / Evaluator / Self-Reflection loop
# ---------------------------------------------------------------------------

def _run_unit_tests(code: str, test_code: str, timeout: int = 10) -> tuple[bool, str]:
    """Run candidate code + unit tests in a temp module. Returns (passed, stderr)."""
    with tempfile.TemporaryDirectory() as tmp:
        module_path = Path(tmp) / "candidate.py"
        module_path.write_text(code + "\n\n" + test_code, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(module_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode == 0, proc.stderr


def run_repair_loop(
    initial_code: str,
    unit_tests: str,
    actor_fn: Callable[[str, Deque[str]], str],
    evaluator_fn: Callable[[str], tuple[bool, str]] = None,
    max_trials: int = 5,
) -> Dict[str, object]:
    """
    3-Actor Reflexion loop:
        Actor M_a  -> proposes candidate code
        Evaluator M_e -> runs unit tests
        Self-Reflection M_sr -> generate_verbal_reflection()

    Stops on success or on duplicate-patch cycle detection.

    Returns a summary dict with keys: success, final_code, trials,
    reflections, stderr.
    """
    evaluator_fn = evaluator_fn or (
        lambda c: _run_unit_tests(c, unit_tests)
    )

    episodic: Deque[str] = deque(maxlen=EPISODIC_CAPACITY)
    seen_hashes: set = set()
    reflections: List[str] = []
    current_code = initial_code
    last_stderr = ""

    for trial in range(1, max_trials + 1):
        candidate = actor_fn(current_code, episodic)

        if is_duplicate_patch(candidate, seen_hashes):
            return {
                "success": False,
                "final_code": current_code,
                "trials": trial,
                "reflections": reflections,
                "stderr": "ERR_DUPLICATE_PATCH_CYCLE",
            }

        passed, stderr = evaluator_fn(candidate)
        last_stderr = stderr

        if passed:
            return {
                "success": True,
                "final_code": candidate,
                "trials": trial,
                "reflections": reflections,
                "stderr": "",
            }

        diag = parse_traceback(stderr)
        reflection = generate_verbal_reflection(diag, candidate, episodic)
        reflections.append(reflection)
        current_code = candidate

    return {
        "success": False,
        "final_code": current_code,
        "trials": max_trials,
        "reflections": reflections,
        "stderr": last_stderr,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    broken = "def add(a, b):\n    return a + b + c\n"
    tests = "assert add(1, 2) == 3\nprint('OK')\n"

    def naive_actor(code: str, episodic: Deque[str]) -> str:
        # Toy actor: strip the undefined `c` on retry
        if "c" in code:
            return code.replace(" + c", "")
        return code

    result = run_repair_loop(broken, tests, naive_actor)
    print(result)