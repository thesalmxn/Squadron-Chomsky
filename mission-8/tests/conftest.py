"""
Shared pytest fixtures + sys.path shim so tests can import the
four root-level modules without installing a package.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402


@pytest.fixture
def blueprint_text():
    return """
Plan: Retrieve black hole mass and double it
#E1 = Search[Cygnus X-1 black hole mass]
#E2 = Lookup[#E1]
#E3 = Multiply[#E2 * 2]
"""


@pytest.fixture
def tool_registry():
    return {
        "Search": lambda a: "21.2 solar masses",
        "Lookup": lambda a: "21.2",
        "Multiply": lambda a: str(float(a.split("*")[0].strip()) * 2)
            if "*" in a else "ERR",
    }