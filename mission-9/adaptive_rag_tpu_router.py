"""
Mission 09 - Part 1: Adaptive RAG Complexity Router & TorchTPU Dispatcher
Squadron Chomsky | USSE Noosphere Subsystem 09 (SEC-09-LMC)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import torch


def get_compute_device() -> Tuple[torch.device, str, torch.dtype]:
    """
    Detect open-source torch_tpu (torch.device('tpu')) with seamless fallback
    to CUDA and CPU, returning (device, backend_label, preferred_dtype).
    """
    try:
        import torch_tpu  # noqa: F401

        if hasattr(torch, "tpu") and torch.tpu.is_available():
            return torch.device("tpu"), "torch_tpu (TPU v5e-1 HBM)", torch.bfloat16
    except Exception:
        pass

    try:
        tpu_dev = torch.device("tpu")
        _ = torch.zeros(1, device=tpu_dev)
        return tpu_dev, "torch_tpu (native device)", torch.bfloat16
    except Exception:
        pass

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), f"CUDA ({torch.cuda.get_device_name(0)})", dtype

    return torch.device("cpu"), "CPU (local fallback)", torch.bfloat16


@dataclass
class RoutingDecision:
    query: str
    complexity_score: float
    parametric_confidence: float
    route: str
    sub_queries: List[str] = field(default_factory=list)
    estimated_ttft_ms: float = 0.0
    baseline_ttft_ms: float = 0.0
    ttft_savings_pct: float = 0.0
    token_savings_pct: float = 0.0


class AdaptiveRAGRouter:
    """
    Hardware-aware query complexity router dispatching across:
      - Route A (No-Retrieval Parametric): score(q) < tau_param
      - Route B (Single-Step Local HBM RAG): tau_param <= score(q) < tau_agent
      - Route C (Multi-Hop Agentic Loop): score(q) >= tau_agent
    """

    def __init__(
        self,
        tau_param: float = 0.35,
        tau_agent: float = 0.70,
        device: torch.device | None = None,
    ) -> None:
        if not (0.0 < tau_param < tau_agent < 1.0):
            raise ValueError("Thresholds must satisfy 0 < tau_param < tau_agent < 1.")
        self.tau_param = tau_param
        self.tau_agent = tau_agent
        if device is None:
            self.device, self.backend_label, self.dtype = get_compute_device()
        else:
            self.device = device
            self.backend_label = str(device)
            self.dtype = torch.bfloat16

        self._temporal_markers = {
            "1987", "post-1987", "current", "latest", "recent", "update",
            "telemetry", "status", "remnant", "collapse", "supernova", "epoch",
        }
        self._multihop_markers = {
            "correlate", "cross-correlate", "compare", "relationship",
            "between", "impact", "cause", "trigger", "and", "versus",
            "timeline", "flux", "neutrino", "timestamp",
        }
        self._domain_entities = {
            "r136", "sn 1987a", "sn1987a", "sanduleak", "-69", "202",
            "tarantula", "30 doradus", "ngc 2070", "lmc", "magellanic",
        }

    def compute_query_complexity(self, query: str) -> Tuple[float, float]:
        """
        Compute normalized lexical/semantic complexity score in [0, 1]
        and inverse parametric confidence using tensor operations on target device.
        """
        tokens = re.findall(r"[a-z0-9\-°]+", query.lower())
        if not tokens:
            return 0.0, 1.0

        token_set = set(tokens)
        length_factor = min(len(tokens) / 22.0, 1.0)
        temporal_hits = len(token_set & self._temporal_markers)
        multihop_hits = len(token_set & self._multihop_markers)
        entity_hits = sum(1 for ent in self._domain_entities if ent in query.lower())
        conjunction_count = sum(1 for t in tokens if t in {"and", "vs", "versus", "while", "then"})

        features = torch.tensor(
            [
                length_factor,
                min(temporal_hits / 2.0, 1.0),
                min(multihop_hits / 3.0, 1.0),
                min(entity_hits / 2.0, 1.0),
                min(conjunction_count / 2.0, 1.0),
            ],
            dtype=torch.float32,
            device=self.device,
        )
        weights = torch.tensor(
            [0.20, 0.25, 0.25, 0.20, 0.10],
            dtype=torch.float32,
            device=self.device,
        )
        score = float(torch.clamp(torch.dot(features, weights), 0.0, 1.0).item())
        parametric_confidence = round(1.0 - score, 4)
        return round(score, 4), parametric_confidence

    def decompose_multihop_query(self, query: str) -> List[str]:
        """
        Decompose complex Route C queries into ordered, atomic sub-queries.
        """
        cleaned = query.strip().rstrip("?.!")
        parts = re.split(
            r"\b(?:and|versus|vs\.?|while|alongside|correlate with|in relation to)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        parts = [p.strip(" ,;:") for p in parts if len(p.strip()) > 4]

        if len(parts) >= 2:
            sub_queries = []
            for idx, part in enumerate(parts, start=1):
                q_str = part if part.endswith("?") else f"{part}?"
                sub_queries.append(f"[Hop {idx}] {q_str[0].upper() + q_str[1:]}")
            return sub_queries

        entities = [
            e
            for e in ["R136", "SN 1987A", "Sanduleak -69° 202", "30 Doradus"]
            if e.lower() in query.lower()
        ]
        if len(entities) >= 2:
            return [
                f"[Hop 1] Retrieve latest observational telemetry for {entities[0]}.",
                f"[Hop 2] Retrieve latest observational telemetry for {entities[1]}.",
                f"[Hop 3] Cross-correlate findings between {entities[0]} and {entities[1]}.",
            ]

        return [
            f"[Hop 1] Retrieve primary factual baseline for: {cleaned}?",
            f"[Hop 2] Verify temporal consistency and cross-domain constraints for: {cleaned}?",
        ]

    def route_query(self, query: str) -> RoutingDecision:
        """
        Route query to Route A, Route B, or Route C and compute TTFT/token savings
        versus a static multi-hop baseline (3 hops, ~420 ms TTFT, ~1,800 context tokens).
        """
        score, param_conf = self.compute_query_complexity(query)

        baseline_ttft_ms = 420.0
        baseline_tokens = 1800

        if score < self.tau_param:
            route = "Route A (No-Retrieval Parametric)"
            sub_queries = []
            est_ttft = 38.0
            est_tokens = 140
        elif score < self.tau_agent:
            route = "Route B (Single-Step Local HBM RAG)"
            sub_queries = [query.strip()]
            est_ttft = 125.0
            est_tokens = 620
        else:
            route = "Route C (Multi-Hop Agentic Loop)"
            sub_queries = self.decompose_multihop_query(query)
            est_ttft = 110.0 * len(sub_queries)
            est_tokens = 520 * len(sub_queries)

        ttft_savings = max(0.0, (baseline_ttft_ms - est_ttft) / baseline_ttft_ms * 100.0)
        token_savings = max(0.0, (baseline_tokens - est_tokens) / baseline_tokens * 100.0)

        return RoutingDecision(
            query=query,
            complexity_score=score,
            parametric_confidence=param_conf,
            route=route,
            sub_queries=sub_queries,
            estimated_ttft_ms=round(est_ttft, 2),
            baseline_ttft_ms=baseline_ttft_ms,
            ttft_savings_pct=round(ttft_savings, 2),
            token_savings_pct=round(token_savings, 2),
        )


def run_self_test() -> None:
    device, label, dtype = get_compute_device()
    print(f"[Part 1] Active Device: {device} | Backend: {label} | DType: {dtype}")
    router = AdaptiveRAGRouter(device=device)

    sample_queries = [
        "What is the speed of light in vacuum?",
        "What is the current post-1987 status of Sanduleak -69° 202 in the LMC?",
        "Cross-correlate R136 ionizing UV flux with SN 1987A neutrino timestamps and remnant expansion.",
    ]

    for q in sample_queries:
        t0 = time.perf_counter()
        decision = router.route_query(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n  Query: {decision.query}")
        print(
            f"  Score: {decision.complexity_score:.4f} | ParamConf: {decision.parametric_confidence:.4f} -> {decision.route}"
        )
        print(
            f"  Est TTFT: {decision.estimated_ttft_ms} ms (Savings: {decision.ttft_savings_pct:.1f}%) | "
            f"Token Savings: {decision.token_savings_pct:.1f}% | Dispatch: {elapsed_ms:.3f} ms"
        )
        for sq in decision.sub_queries:
            print(f"    - {sq}")

    assert router.route_query(sample_queries[0]).route.startswith("Route A")
    assert router.route_query(sample_queries[1]).route.startswith("Route B")
    assert router.route_query(sample_queries[2]).route.startswith("Route C")
    print("\n[PASS] Part 1 AdaptiveRAGRouter verified.")


if __name__ == "__main__":
    run_self_test()
