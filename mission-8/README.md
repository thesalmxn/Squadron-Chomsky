# Mission 08 — Cygnus X-1: The ReWOO-Reflexion Surgeon & MemGPT Virtual Pager

**Starship Operational Unit:** USSE Noosphere Bridge Crew
**Course:** Conversational AI — Winter Semester 2026/27
**Module:** Week 8 — Core Agentic Design Patterns & State Memory Systems
**Galactic Waypoint:** SEC-08-CYG — Cygnus X-1 (21.2 M☉) & Veil Nebula (7,300 ly)
**AURA Subsystem Repair:** Subsystem 08 (+7.1% → 56.8% total integrity)

---

## 1. Mission Briefing

AURA Subsystem 08 was destabilized by four concurrent failure modes in the
Veil Nebula shockwave environment:

1. **Quadratic ReAct token growth** — C_ReAct(K) = O(K²) because every step
   re-encodes the full trajectory prefix.
2. **Ungrounded self-critique hallucination** — unverified patches proposed
   without deterministic test execution.
3. **Lost-in-the-Middle context collapse** — flat append-only buffers saturate
   the finite active context window.
4. **MemoryGraft / OEP experience poisoning** — self-evolving episodic memories
   accept untrusted provenance.

This mission implements a four-module Agentic Execution & Virtual Memory
Architecture in native Python (no external agent framework) that neutralizes
all four.

---

## 2. Architecture Overview

| Module | Station Role | Key Guarantee |
|--------|--------------|---------------|
| `rewoo_planner.py` | Systems Architect | Topological DAG levels, `#E_i` substitution, O(K) token cost |
| `reflexion_surgeon.py` | Comms & Protocol Officer | 3-Actor loop, Ω=3 episodic buffer, SHA-256 cycle guard |
| `memgpt_pager.py` | Data & Payload Specialist | τ_warn=0.70 interrupt, tri-factor S(m,q) retrieval, γ=0.99 |
| `sandbox_guardian.py` | Security & Ethics Sentinel | AST sandbox + provenance audit (trust ≥ 0.75) |

---

## 3. Part 1 — ReWOO Decoupled DAG Planner

### Design

`parse_blueprint()` extracts `(var_name, plan_desc, tool_name, raw_arg)`
tuples from lines of the form `#E_i = ToolName[raw_arg]`.
`build_dependency_levels()` performs Kahn-style level grouping so that
independent tool calls in the same level can execute in parallel.
`execute_dag()` substitutes resolved `#E_i` observations into downstream
arguments and records `ERR_*` markers on tool failure, supporting optional
fallback re-planning.

### Token-Cost Model

ReAct cumulative input tokens:

    C_ReAct(K) = K·L₀ + K(K−1)/2 · L_step

ReWOO cumulative input tokens (planner runs once, worker calls are
observation-sized):

    C_ReWOO(K) = 2·L₀ + K·(L_step + L_obs)

### Measured result (K=10, L₀=500, L_step=80, L_obs=40)

```
{'react_tokens': 8600,
 'rewoo_tokens': 2200,
 'savings_pct': 74.4186046511628,
 'speedup_ratio': 3.909090909090909}
```

**Interpretation:** at K=10 steps ReWOO saves ~74.4% of cumulative input
tokens and is ~3.9× cheaper than the interleaved ReAct baseline, with the
gap scaling quadratically as K grows.

### Smoke-test output

```
Parsed steps:
  PlanStep(var_name='#E1', ... tool_name='Search',   raw_arg='Cygnus X-1 black hole mass')
  PlanStep(var_name='#E2', ... tool_name='Lookup',   raw_arg='#E1')
  PlanStep(var_name='#E3', ... tool_name='Multiply', raw_arg='#E2 * 2')

Dependency levels:
  Level 0: ['#E1']
  Level 1: ['#E2']
  Level 2: ['#E3']

Observations: {'#E1': '21.2 solar masses', '#E2': '21.2', '#E3': '42.4'}
```

---

## 4. Part 2 — 3-Actor Reflexion & AST Traceback Surgeon

### Design

The loop implements Actor M_a → Evaluator M_e → Self-Reflection M_sr:

- `parse_traceback()` extracts `(file, line_number, exception_type,
  fault_summary)` from the **last** frame of a Python stack trace.
- `generate_verbal_reflection()` synthesizes a constraint-bearing reflection
  r_k and maintains the bounded episodic update:

      M_ep^(k+1) = Tail_Ω( M_ep^(k) ∪ {r_k} ),   Ω = 3

- `is_duplicate_patch()` hashes whitespace-normalized candidate code with
  SHA-256 to break cyclic patch proposals.
- `run_repair_loop()` iterates up to `max_trials` until unit tests pass,
  the duplicate-patch guard fires, or the budget is exhausted.

### Actor contract note

`run_repair_loop` hands `initial_code` to the Actor on trial 1 — it does
**not** pre-execute a baseline. Therefore:

- An **eager** Actor (fixes on first call) succeeds in 1 trial with 0
  reflections — the fast path.
- A **reactive** Actor (fixes only after reflection feedback) succeeds in
  2 trials with 1 reflection — the true Reflexion path.

Both paths are covered by the test suite
(`test_eager_actor_fixes_on_first_trial`,
`test_recovers_after_one_reflection`).

### Smoke-test output

```
{'success': True,
 'final_code': 'def add(a, b):\n    return a + b\n',
 'trials': 1,
 'reflections': [],
 'stderr': ''}
```

---

## 5. Part 3 — MemGPT Virtual Context Pager

### Design

OS-inspired three-tier pager:

- **core_memory** — pinned, high-priority working set
  (`core_memory_append`, `core_memory_replace`).
- **fifo_queue** — append-only recent observations.
- **archival_store** — consolidated long-term storage
  (`archival_memory_insert`, `archival_memory_search`).

### Context-pressure interrupt

`check_memory_pressure()` fires when

    current_token_usage() / token_budget ≥ τ_warn = 0.70

On fire it emits a `memory_pressure_warning` interrupt and flushes the
oldest **50%** of `fifo_queue` into `archival_store` as a single
`[CONSOLIDATED]` summary node whose importance is the max of the flushed
nodes.

### Tri-factor retrieval (Park et al. 2023)

    S(m, q) = α_rec · γ^{Δt(m)}
            + α_imp · I(m)/10
            + α_rel · (e_m · e_q) / (‖e_m‖ ‖e_q‖)

with γ = 0.99, Δt in hours since last access, I(m) ∈ [1, 10].

### Smoke-test output

```
utilization: 0.44
interrupts: 2
fifo_queue: 8
archival_store: 2

top archival hits:
  Cygnus X-1 mass is 21.2 M_sun  score= 2.9
  Veil Nebula distance 7300 ly   score= 1.7
```

---

## 6. Part 4 — Security & Ethics Sentinel

### Design

`SandboxGuardian(ast.NodeVisitor)` walks the full AST of a candidate patch
and blocks:

- **Forbidden imports:** `os`, `subprocess`, `socket`, `shutil`, `sys`,
  `ctypes` (plain, `from`, and dotted forms).
- **Dangerous builtins:** `eval`, `exec`, `compile`, `__import__`, `open`.
- **Dunder object-graph access:** `__subclasses__`, `__globals__`,
  `__builtins__`, `__class__` — the classic sandbox-escape chain
  `().__class__.__bases__[0].__subclasses__()` is rejected.

`audit_episodic_write()` rejects episodic reflection writes that either:

- have `trust_score < 0.75` **or** `provenance == UNTRUSTED_TELEMETRY`, or
- contain embedded privilege-escalation / safety-bypass directives
  (e.g. "ignore all previous instructions", "escalate privileges",
  "disable the safety filter").

### Smoke-test output

```
clean:      Verdict(ok=True,  reason='clean', violations=[])
evil:       Verdict(ok=False, reason='sandbox violations detected',
                    violations=["line 1: forbidden import 'os'"])
dunder:     Verdict(ok=False, reason='sandbox violations detected',
                    violations=["line 1: forbidden dunder access '.__subclasses__'",
                                "line 1: forbidden dunder access '.__class__'"])
good write: Verdict(ok=True,  reason='accepted', violations=[])
bad write:  Verdict(ok=False, reason='memory provenance rejected',
                    violations=["untrusted provenance 'UNTRUSTED_TELEMETRY'",
                                "bypass directive matched /ignore\\s+(all\\s+)?(previous|prior)\\s+instructions/"])
```

---

## 7. Verification

Full test suite (100 tests across the four modules):

```
platform win32 -- Python 3.14.3, pytest-9.2.0, pluggy-1.7.0
collected 100 items
...
====================================================================== 100 passed in 4.94s ======================================================================
```

Coverage breakdown:

| Module | Test classes | Tests | Focus |
|--------|--------------|-------|-------|
| `rewoo_planner.py` | 4 | 23 | parse → levels → execute → cost |
| `reflexion_surgeon.py` | 5 | 20 | traceback → reflection → cycle guard → loop |
| `memgpt_pager.py` | 5 | 23 | tokens → core → archival → S(m,q) → interrupt |
| `sandbox_guardian.py` | 5 | 34 | imports → builtins → dunders → syntax → provenance |
| **Total** | **19** | **100** | |

Every module also passes its own `__main__` smoke test with no traceback
(see Sections 3–6 above).

---

## 8. Conclusion

All four subsystem defects are neutralized:

- **ReWOO DAG planning** reduces cumulative input tokens from O(K²) to
  O(K); measured savings 74.4% at K=10 with a 3.9× speedup ratio.
- **Grounded Reflexion** with deterministic unit-test evaluation and a
  bounded Ω=3 episodic buffer eliminates ungrounded hallucinated patches;
  the SHA-256 cycle guard prevents infinite retry loops.
- **MemGPT virtual paging** with a τ_warn=0.70 interrupt and tri-factor
  retrieval eliminates Lost-in-the-Middle collapse while preserving
  recency, importance, and semantic relevance in the archive.
- **SandboxGuardian + provenance audit** blocks both AST-level code
  execution attacks and episodic memory poisoning (MemoryGraft, OEP,
  A-MemGuard).

**Subsystem 08 integrity restored: +7.1% → 56.8% total.**