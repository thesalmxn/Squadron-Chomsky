# Mission 09: The Tarantula Relay & The TorchTPU Epistemic Router

**Squadron Chomsky** — Starship Operational Unit: *USSE Noosphere* Bridge Crew  
**Waypoint:** `SEC-09-LMC` (Tarantula Nebula / 30 Doradus / NGC 2070 & SN 1987A)  
**Target Subsystem:** AURA Subsystem 09 (`+7.1% -> 63.9%` integrity)

## Overview

Mission 09 implements a modular retrieval, reflection, indexing, and adversarial-defense pipeline in Python and PyTorch with automatic `torch_tpu` (`torch.device("tpu")`) detection and fallback to `cuda` and `cpu`:

- **Adaptive Complexity Router (`adaptive_rag_tpu_router.py`):** Selects the compute device (`torch_tpu` -> `cuda` -> `cpu`), scores query complexity, routes queries across Route A (parametric), Route B (single-step local RAG), and Route C (multi-hop decomposition), and estimates TTFT and token savings.
- **CRAG & Self-RAG Protocol (`crag_selfrag_protocol.py`):** Evaluates retrieval confidence into `CORRECT`, `AMBIGUOUS`, and `INCORRECT` bands, filters atomic sentence strips, and scores candidate response beams using Self-RAG reflection signals.
- **TorchTPU `bfloat16` ColBERT MaxSim Indexer (`torchtpu_hbm_indexer.py`):** Stores normalized token embeddings in `torch.bfloat16`, computes masked late-interaction MaxSim scores via `torch.einsum`, and resolves temporal-authority contradictions (such as pre-1987 catalogs vs. post-1987 SN 1987A records).
- **Route-Hijack & Sponge-Loop Sentinel (`route_hijack_sentinel.py`):** Strips spoofed directives and evaluation/support tags from relay chunks, enforces a `K_max = 3` hop ceiling, and halts repetitive query loops when Jaccard similarity reaches `J >= 0.85`.
- **Verification Runner (`run_mission_09.py`):** Runs self-tests across all four modules and executes an end-to-end Subsystem 09 verification pass.

## Repository Contents

- `adaptive_rag_tpu_router.py`
- `crag_selfrag_protocol.py`
- `torchtpu_hbm_indexer.py`
- `route_hijack_sentinel.py`
- `run_mission_09.py`
- `mission-09-doc.tex` / `mission-09-doc.pdf`
- `README.md`

## Setup & Execution

### 1. Create and Activate a Virtual Environment

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (Command Prompt):
.\.venv\Scripts\activate.bat


# macOS / Linux:
source .venv/bin/activate
