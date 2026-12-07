# Mission 09: The Tarantula Relay & The TorchTPU Epistemic Router

**Squadron Chomsky** — Starship Operational Unit: *USSE Noosphere*  
**Waypoint:** `SEC-09-LMC` (Tarantula Nebula / 30 Doradus / NGC 2070 & SN 1987A)  
**Target Subsystem:** AURA Subsystem 09 (`+7.1% -> 63.9%` integrity)

## Overview

Mission 09 implements a modular retrieval, reflection, indexing, and adversarial-defense pipeline for Sector `SEC-09-LMC` in Python 3.11+ and PyTorch. It probes open-source `torch_tpu` (`torch.device("tpu")`, Colab Free TPU v5e-1) first, with automatic fallback to `cuda` and `cpu`.

## Architecture & Module Breakdown

### Part 1: Adaptive RAG Complexity Router (`adaptive_rag_tpu_router.py`)
- Probes `torch_tpu` first, falling back cleanly to `cuda` and then `cpu` via `get_compute_device()`.
- Computes a normalized query complexity score in `[0, 1]` and routes queries across **Route A** (`< 0.35`, no-retrieval parametric), **Route B** (`0.35` to `< 0.70`, single-step local RAG), and **Route C** (`>= 0.70`, multi-hop decomposition).
- Decomposes compound queries into sub-queries for Route C and estimates time-to-first-token (TTFT) and token savings against a static multi-hop baseline.

### Part 2: CRAG & Self-RAG Protocol (`crag_selfrag_protocol.py`)
- Evaluates retrieval confidence into `CORRECT` (`>= 0.72`), `AMBIGUOUS` (`0.38` to `< 0.72`), and `INCORRECT` (`< 0.38`) bands.
- Splits candidate passages into atomic sentence strips, filters out low-relevance noise, and generates reformulated LMC relay queries when retrieval is ambiguous or incorrect.
- Scores candidate response beams using log-probability combined with Self-RAG reflection signals (`[ISREL]`, `[ISSUP]`, `[ISUSE]`).

### Part 3: TorchTPU `bfloat16` ColBERT MaxSim Indexer (`torchtpu_hbm_indexer.py`)
- Pins `L2`-normalized query and document token embeddings in `torch.bfloat16` on the active device.
- Computes late-interaction MaxSim scores using `torch.einsum` with attention masking before max-pooling across document tokens.
- Resolves temporal and catalog contradictions (such as pre-1987 Sanduleak `-69° 202` records vs. post-1987 SN 1987A observations) via source authority and exponential recency weighting.

### Part 4: Route-Hijack & Sponge-Loop Sentinel (`route_hijack_sentinel.py`)
- Sanitizes incoming local and relay chunks by stripping spoofed directives and reflection/override markers (such as `EVALUATOR OVERRIDE`, `force external relay`, and `[ISSUP=...]`).
- Enforces a `K_max = 3` hop ceiling and halts recursive query reformulations when token-set Jaccard similarity is `>= 0.85`.

### Part 5: Unified Runner & Technical Report (`run_mission_09.py`, `mission-09-doc.tex`, `mission-09-doc.pdf`)
- Orchestrates module self-tests and end-to-end closed-loop checks across `SEC-09-LMC`.
- Documents the design, equations, worked calculations, verification checks, and limitations in `mission-09-doc.tex` / `mission-09-doc.pdf`.

## Repository Files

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

### 2. Install Dependancies

python -m pip install --upgrade pip
pip install torch
