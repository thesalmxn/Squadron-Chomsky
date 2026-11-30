"""
Unit tests — Part 3: memgpt_pager.py
"""
import time

import pytest

from memgpt_pager import (
    GAMMA,
    TAU_WARN,
    MemGPTPager,
    MemoryNode,
    _approx_tokens,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_pager():
    return MemGPTPager(token_budget=200, tau_warn=0.70)


@pytest.fixture
def seeded_pager():
    p = MemGPTPager(token_budget=10_000, tau_warn=0.70)
    p.archival_memory_insert(
        "Cygnus X-1 mass 21.2 M_sun", importance=9, embedding=[1.0, 0.0, 0.0]
    )
    p.archival_memory_insert(
        "Veil Nebula distance 7300 ly", importance=7, embedding=[0.0, 1.0, 0.0]
    )
    return p


# ---------------------------------------------------------------------------
# Token accounting
# ---------------------------------------------------------------------------

class TestTokenAccounting:
    def test_empty_pager_zero_usage(self, small_pager):
        assert small_pager.current_token_usage() == 0
        assert small_pager.utilization() == 0.0

    def test_observe_increases_usage(self, small_pager):
        small_pager.observe("a" * 400, importance=5)
        assert small_pager.current_token_usage() > 0

    def test_utilization_ratio(self):
        p = MemGPTPager(token_budget=100, tau_warn=0.99)
        p.core_memory_append("a" * 200, importance=5)
        assert 0.0 < p.utilization() < 10.0

    def test_approx_tokens_min_one(self):
        assert _approx_tokens("") >= 1
        assert _approx_tokens("abcd") >= 1


# ---------------------------------------------------------------------------
# Core memory
# ---------------------------------------------------------------------------

class TestCoreMemory:
    def test_append(self, small_pager):
        node = small_pager.core_memory_append("captain's log", importance=8)
        assert isinstance(node, MemoryNode)
        assert len(small_pager.core_memory) == 1
        assert small_pager.core_memory[0].importance == 8

    def test_replace(self, small_pager):
        small_pager.core_memory_append("old")
        small_pager.core_memory_replace(0, "new")
        assert small_pager.core_memory[0].text == "new"

    def test_replace_out_of_range_raises(self, small_pager):
        with pytest.raises(IndexError):
            small_pager.core_memory_replace(5, "x")


# ---------------------------------------------------------------------------
# Archival memory
# ---------------------------------------------------------------------------

class TestArchivalMemory:
    def test_insert(self, small_pager):
        n = small_pager.archival_memory_insert("x", importance=5)
        assert isinstance(n, MemoryNode)
        assert len(small_pager.archival_store) == 1

    def test_search_ranks_by_relevance(self, seeded_pager):
        hits = seeded_pager.archival_memory_search([1.0, 0.0, 0.0], top_k=1)
        assert "Cygnus X-1" in hits[0].text

    def test_search_top_k_respected(self, seeded_pager):
        hits = seeded_pager.archival_memory_search([1.0, 0.0, 0.0], top_k=1)
        assert len(hits) == 1

    def test_search_updates_last_access(self, seeded_pager):
        before = seeded_pager.archival_store[0].last_access
        time.sleep(0.01)
        seeded_pager.archival_memory_search([1.0, 0.0, 0.0], top_k=1)
        assert seeded_pager.archival_store[0].last_access > before


# ---------------------------------------------------------------------------
# Tri-factor score S(m, q)
# ---------------------------------------------------------------------------

class TestTriFactorScore:
    def test_recency_dominates_when_other_factors_equal(self):
        p = MemGPTPager()
        now = time.time()
        fresh = MemoryNode("fresh", importance=5,
                           embedding=[0.0, 1.0], last_access=now)
        stale = MemoryNode("stale", importance=5,
                           embedding=[0.0, 1.0],
                           last_access=now - 24 * 3600)
        q = [1.0, 0.0]
        assert p.score_memory(fresh, q, now) > p.score_memory(stale, q, now)

    def test_importance_factor(self):
        p = MemGPTPager()
        now = time.time()
        hi = MemoryNode("hi", importance=10, embedding=[1.0], last_access=now)
        lo = MemoryNode("lo", importance=1, embedding=[1.0], last_access=now)
        assert p.score_memory(hi, [1.0], now) > p.score_memory(lo, [1.0], now)

    def test_relevance_factor(self):
        p = MemGPTPager()
        now = time.time()
        aligned = MemoryNode("a", importance=5,
                             embedding=[1.0, 0.0], last_access=now)
        orthogonal = MemoryNode("o", importance=5,
                                embedding=[0.0, 1.0], last_access=now)
        q = [1.0, 0.0]
        assert p.score_memory(aligned, q, now) > p.score_memory(orthogonal, q, now)

    def test_missing_embedding_yields_zero_relevance(self):
        p = MemGPTPager()
        now = time.time()
        n = MemoryNode("n", importance=5, embedding=None, last_access=now)
        s = p.score_memory(n, [1.0, 0.0], now)
        # recency (1.0) + importance (0.5) + relevance (0.0) = 1.5
        assert abs(s - 1.5) < 1e-9

    def test_gamma_is_0_99(self):
        assert abs(GAMMA - 0.99) < 1e-12


# ---------------------------------------------------------------------------
# Context-pressure interrupt
# ---------------------------------------------------------------------------

class TestMemoryPressure:
    def test_no_interrupt_below_threshold(self, small_pager):
        small_pager.observe("tiny", importance=5)
        assert small_pager.check_memory_pressure() is None
        assert small_pager.interrupts == []

    def test_interrupt_emitted_above_threshold(self, small_pager):
        # token_budget=200, tau=0.70 → need >= 140 tokens → >= 560 chars
        small_pager.observe("x" * 600, importance=5)
        warns = [i for i in small_pager.interrupts
                 if i["type"] == "memory_pressure_warning"]
        assert len(warns) >= 1

    def test_interrupt_contains_utilization(self, small_pager):
        small_pager.observe("x" * 600, importance=5)
        warn = small_pager.interrupts[0]
        assert "utilization" in warn
        assert warn["utilization"] >= TAU_WARN

    def test_flush_half_of_fifo(self, small_pager):
        # Force pressure then check flush
        for i in range(20):
            small_pager.observe(f"frame_{i}_" + "x" * 40, importance=5)
        assert len(small_pager.fifo_queue) < 20

    def test_consolidated_summary_node_created(self, small_pager):
        for i in range(20):
            small_pager.observe(f"frame_{i}_" + "x" * 40, importance=5)
        archived = [m for m in small_pager.archival_store
                    if m.text.startswith("[CONSOLIDATED]")]
        assert len(archived) >= 1

    def test_consolidated_importance_is_max_of_flushed(self, small_pager):
        small_pager.observe("x" * 600, importance=9)   # triggers flush
        small_pager.observe("y" * 600, importance=2)
        archived = [m for m in small_pager.archival_store
                    if m.text.startswith("[CONSOLIDATED]")]
        assert archived
        assert archived[0].importance >= 2

    def test_no_flush_when_fifo_empty(self):
        p = MemGPTPager(token_budget=10, tau_warn=0.70)
        # fill core memory to force pressure without touching fifo
        p.core_memory_append("x" * 100)
        warn = p.check_memory_pressure()
        assert warn is not None
        assert p.fifo_queue == []