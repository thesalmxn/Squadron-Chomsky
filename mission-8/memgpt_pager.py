"""
Mission 08 — Part 3: MemGPT Virtual Context Pager & Tri-Factor Retriever
USSE Noosphere | SEC-08-CYG | AURA Subsystem 08
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TAU_WARN = 0.70          # context-pressure interrupt threshold
GAMMA = 0.99             # recency decay base (Park et al. 2023)

ALPHA_REC = 1.0          # recency weight
ALPHA_IMP = 1.0          # importance weight
ALPHA_REL = 1.0          # relevance weight


def _approx_tokens(text: str) -> int:
    """Cheap token estimator: ~4 chars per token."""
    return max(1, len(text) // 4)


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MemoryNode:
    text: str
    importance: int = 5                 # 1..10
    embedding: Optional[List[float]] = None
    last_access: float = field(default_factory=time.time)
    token_count: int = 0

    def __post_init__(self):
        if self.token_count == 0:
            self.token_count = _approx_tokens(self.text)


# ---------------------------------------------------------------------------
# MemGPT Virtual Context Pager
# ---------------------------------------------------------------------------

class MemGPTPager:
    """
    OS-inspired virtual context pager.

    - core_memory:          pinned, high-priority working set (list of str)
    - fifo_queue:           append-only recent observations (list[MemoryNode])
    - archival_store:       long-term consolidated storage (list[MemoryNode])

    Auto-interrupt: when current_token_usage() / token_budget >= tau_warn,
    emit 'memory_pressure_warning' and flush the oldest 50% of fifo_queue
    into archival_store as a consolidated summary node.
    """

    def __init__(self, token_budget: int = 4096, tau_warn: float = TAU_WARN):
        self.token_budget = token_budget
        self.tau_warn = tau_warn

        self.core_memory: List[MemoryNode] = []
        self.fifo_queue: List[MemoryNode] = []
        self.archival_store: List[MemoryNode] = []

        self.interrupts: List[Dict[str, object]] = []

    # ---- token accounting -------------------------------------------------

    def current_token_usage(self) -> int:
        return (
            sum(n.token_count for n in self.core_memory)
            + sum(n.token_count for n in self.fifo_queue)
        )

    def utilization(self) -> float:
        return self.current_token_usage() / self.token_budget

    # ---- core memory ------------------------------------------------------

    def core_memory_append(self, text: str, importance: int = 7) -> MemoryNode:
        node = MemoryNode(text=text, importance=importance)
        self.core_memory.append(node)
        self.check_memory_pressure()
        return node

    def core_memory_replace(self, index: int, text: str) -> None:
        if not (0 <= index < len(self.core_memory)):
            raise IndexError(f"core_memory index {index} out of range")
        self.core_memory[index] = MemoryNode(text=text)
        self.check_memory_pressure()

    # ---- archival memory --------------------------------------------------

    def archival_memory_insert(
        self, text: str, importance: int = 5,
        embedding: Optional[List[float]] = None,
    ) -> MemoryNode:
        node = MemoryNode(text=text, importance=importance, embedding=embedding)
        self.archival_store.append(node)
        return node

    def archival_memory_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        now: Optional[float] = None,
    ) -> List[MemoryNode]:
        now = now or time.time()
        scored = [
            (self.score_memory(m, query_embedding, now), m)
            for m in self.archival_store
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = [m for _, m in scored[:top_k]]
        for m in top:
            m.last_access = now
        return top

    # ---- tri-factor retrieval scoring ------------------------------------

    def score_memory(
        self,
        m: MemoryNode,
        query_embedding: List[float],
        now: Optional[float] = None,
    ) -> float:
        """
        S(m, q) = α_rec * γ^Δt(m)
                + α_imp * I(m)/10
                + α_rel * (e_m · e_q) / (||e_m|| ||e_q||)
        """
        now = now or time.time()
        dt_hours = max(0.0, (now - m.last_access) / 3600.0)

        recency = ALPHA_REC * (GAMMA ** dt_hours)
        importance = ALPHA_IMP * (m.importance / 10.0)

        if m.embedding and query_embedding:
            denom = _norm(m.embedding) * _norm(query_embedding)
            relevance = (
                ALPHA_REL * (_dot(m.embedding, query_embedding) / denom)
                if denom > 0 else 0.0
            )
        else:
            relevance = 0.0

        return recency + importance + relevance

    # ---- context-pressure interrupt --------------------------------------

    def check_memory_pressure(self) -> Optional[Dict[str, object]]:
        """
        When utilization >= tau_warn:
          1. emit 'memory_pressure_warning' interrupt
          2. flush oldest 50% of fifo_queue into archival_store as one
             consolidated summary node.
        """
        if self.utilization() < self.tau_warn:
            return None

        warning = {
            "type": "memory_pressure_warning",
            "utilization": self.utilization(),
            "token_usage": self.current_token_usage(),
            "token_budget": self.token_budget,
        }
        self.interrupts.append(warning)

        if not self.fifo_queue:
            return warning

        flush_n = max(1, len(self.fifo_queue) // 2)
        flushed = self.fifo_queue[:flush_n]
        self.fifo_queue = self.fifo_queue[flush_n:]

        summary_text = " | ".join(n.text for n in flushed)
        summary = MemoryNode(
            text=f"[CONSOLIDATED] {summary_text}",
            importance=max(n.importance for n in flushed),
        )
        self.archival_store.append(summary)

        return warning

    # ---- observation ingress ---------------------------------------------

    def observe(self, text: str, importance: int = 5) -> MemoryNode:
        """Append a new observation to the FIFO queue."""
        node = MemoryNode(text=text, importance=importance)
        self.fifo_queue.append(node)
        self.check_memory_pressure()
        return node


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pager = MemGPTPager(token_budget=200, tau_warn=0.70)

    for i in range(20):
        pager.observe(f"telemetry frame {i}: X-ray flux spike detected", importance=6)

    print("utilization:", round(pager.utilization(), 3))
    print("interrupts:", len(pager.interrupts))
    print("fifo_queue:", len(pager.fifo_queue))
    print("archival_store:", len(pager.archival_store))

    pager.archival_memory_insert("Cygnus X-1 mass is 21.2 M_sun", importance=9,
                                 embedding=[1.0, 0.0, 0.0])
    pager.archival_memory_insert("Veil Nebula distance 7300 ly", importance=7,
                                 embedding=[0.0, 1.0, 0.0])

    hits = pager.archival_memory_search([1.0, 0.0, 0.0], top_k=2)
    print("\ntop archival hits:")
    for h in hits:
        print(" ", h.text, "score=", round(pager.score_memory(h, [1.0, 0.0, 0.0]), 3))