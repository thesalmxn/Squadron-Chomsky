"""
Mission 09 - Part 3: TorchTPU bfloat16 ColBERT MaxSim Indexer & Contradiction Resolver
Squadron Chomsky | USSE Noosphere Subsystem 09 (SEC-09-LMC)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from adaptive_rag_tpu_router import get_compute_device


@dataclass
class EpistemicClaim:
    claim_id: str
    statement: str
    authority: float
    year_published: int
    source_name: str
    epistemic_weight: float = 0.0


class TorchTPUHBMIndexer:
    """
    In-HBM late-interaction ColBERT MaxSim token indexer pinned in torch.bfloat16
    on TPU/CUDA/CPU device memory.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        device: torch.device | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        if device is None:
            self.device, self.backend_label, _ = get_compute_device()
        else:
            self.device = device
            self.backend_label = str(device)
        self.dtype = torch.bfloat16

        self.doc_ids: List[str] = []
        self.doc_texts: List[str] = []
        self.doc_embeddings: torch.Tensor | None = None
        self.doc_mask: torch.Tensor | None = None

    def _hash_tokenize_embed(self, text: str) -> torch.Tensor:
        """
        Deterministic unit-normalized token embedding generator (L, D) in bfloat16
        for self-contained systolic array execution without external model downloads.
        """
        tokens = text.lower().split()
        if not tokens:
            tokens = ["<empty>"]
        vecs = []
        for tok in tokens:
            seed = abs(hash(tok)) % (2**31 - 1)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            v = torch.randn(self.embed_dim, generator=gen, dtype=torch.float32)
            v = F.normalize(v, p=2, dim=-1)
            vecs.append(v)
        stacked = torch.stack(vecs, dim=0).to(device=self.device, dtype=self.dtype)
        return stacked

    def index_documents(
        self,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        precomputed_tokens: Sequence[torch.Tensor] | None = None,
    ) -> None:
        """
        Pin padded, L2-normalized document token embeddings in device HBM (bfloat16).
        """
        if len(doc_ids) != len(doc_texts):
            raise ValueError("doc_ids and doc_texts must have equal length.")

        self.doc_ids = list(doc_ids)
        self.doc_texts = list(doc_texts)

        token_tensors: List[torch.Tensor] = []
        for idx, text in enumerate(doc_texts):
            if precomputed_tokens is not None:
                t = F.normalize(precomputed_tokens[idx].float(), p=2, dim=-1).to(
                    device=self.device, dtype=self.dtype
                )
            else:
                t = self._hash_tokenize_embed(text)
            token_tensors.append(t)

        num_docs = len(token_tensors)
        max_len = max(t.shape[0] for t in token_tensors)

        padded = torch.zeros(
            (num_docs, max_len, self.embed_dim), device=self.device, dtype=self.dtype
        )
        mask = torch.zeros((num_docs, max_len), device=self.device, dtype=torch.bool)

        for idx, t in enumerate(token_tensors):
            seq_len = t.shape[0]
            padded[idx, :seq_len, :] = t
            mask[idx, :seq_len] = True

        self.doc_embeddings = padded
        self.doc_mask = mask

    def compute_maxsim(
        self,
        query_embeddings: torch.Tensor,
        doc_embeddings: torch.Tensor | None = None,
        doc_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Vectorized ColBERT MaxSim using batched einsum in bfloat16:
          MaxSim(Q, D) = sum_{i=1}^{|Q|} max_{j=1}^{|D|} (E_{Q,i} . E_{D,j}^T)
        with padding mask applied before max-pooling over document tokens j.
        """
        docs = self.doc_embeddings if doc_embeddings is None else doc_embeddings
        mask = self.doc_mask if doc_mask is None else doc_mask

        if docs is None:
            raise RuntimeError("No documents indexed in HBM.")

        q = F.normalize(query_embeddings.float(), p=2, dim=-1).to(
            device=self.device, dtype=self.dtype
        )
        d = F.normalize(docs.float(), p=2, dim=-1).to(
            device=self.device, dtype=self.dtype
        )

        sim_matrix = torch.einsum("id,mjd->mij", q, d)

        if mask is not None:
            expanded_mask = mask.to(self.device).unsqueeze(1)
            sim_matrix = sim_matrix.masked_fill(~expanded_mask, float("-inf"))

        max_per_query_token = sim_matrix.max(dim=-1).values
        maxsim_scores = max_per_query_token.float().sum(dim=-1)
        return maxsim_scores

    def search(self, query_text: str, top_k: int = 3) -> List[Tuple[str, float, str]]:
        q_emb = self._hash_tokenize_embed(query_text)
        scores = self.compute_maxsim(q_emb)
        k = min(top_k, len(self.doc_ids))
        top_vals, top_idxs = torch.topk(scores, k=k)
        results: List[Tuple[str, float, str]] = []
        for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            results.append((self.doc_ids[idx], round(val, 4), self.doc_texts[idx]))
        return results


class EpistemicContradictionResolver:
    """
    Reconciles conflicting cross-era claims using authority + temporal decay weighting:
      W(c) = alpha_auth * Authority(c) + (1 - alpha_auth) * exp(-lambda * (T_curr - T_pub))
    """

    def __init__(
        self,
        alpha_auth: float = 0.55,
        decay_lambda: float = 0.08,
        current_year: int = 2026,
    ) -> None:
        if not (0.0 <= alpha_auth <= 1.0):
            raise ValueError("alpha_auth must be in [0, 1].")
        self.alpha_auth = alpha_auth
        self.decay_lambda = decay_lambda
        self.current_year = current_year

    def score_claim(self, claim: EpistemicClaim) -> float:
        delta_t = max(0, self.current_year - claim.year_published)
        temporal_freshness = math.exp(-self.decay_lambda * delta_t)
        weight = (
            self.alpha_auth * claim.authority
            + (1.0 - self.alpha_auth) * temporal_freshness
        )
        claim.epistemic_weight = round(weight, 4)
        return claim.epistemic_weight

    def resolve(self, claims: List[EpistemicClaim]) -> Tuple[EpistemicClaim, List[EpistemicClaim]]:
        if not claims:
            raise ValueError("At least one claim is required.")
        for c in claims:
            self.score_claim(c)
        ranked = sorted(claims, key=lambda c: c.epistemic_weight, reverse=True)
        return ranked[0], ranked


def run_self_test() -> None:
    device, label, _ = get_compute_device()
    indexer = TorchTPUHBMIndexer(embed_dim=64, device=device)

    docs = [
        "Sanduleak -69 202 exploded as core-collapse Supernova 1987A in the LMC.",
        "Cluster R136 ionizes the surrounding hydrogen filaments of NGC 2070.",
        "Standard plasma coolant valve pressure nominal on deck four.",
    ]
    indexer.index_documents(["DOC-87A", "DOC-R136", "DOC-ENG"], docs)
    assert indexer.doc_embeddings is not None
    assert indexer.doc_embeddings.dtype == torch.bfloat16

    hits = indexer.search("Sanduleak -69 202 Supernova 1987A", top_k=2)
    assert hits[0][0] == "DOC-87A"

    resolver = EpistemicContradictionResolver(alpha_auth=0.55, decay_lambda=0.08, current_year=2026)
    claims = [
        EpistemicClaim(
            claim_id="CAT-1970",
            statement="Sanduleak -69° 202 is an intact B3 Iab blue supergiant star.",
            authority=0.75,
            year_published=1970,
            source_name="Sanduleak LMC Objective-Prism Catalog (1970)",
        ),
        EpistemicClaim(
            claim_id="IAU-1987A",
            statement="Sanduleak -69° 202 underwent core-collapse on 1987-02-23, becoming SN 1987A.",
            authority=0.98,
            year_published=2025,
            source_name="USSE Noosphere & IAU Supernova Remnant Telemetry",
        ),
    ]
    winner, ranked = resolver.resolve(claims)
    assert winner.claim_id == "IAU-1987A"

    print(
        f"[Part 3] HBM Indexer DType: {indexer.doc_embeddings.dtype} on {label} | "
        f"Top Hit: {hits[0][0]} (MaxSim={hits[0][1]})"
    )
    print(
        f"[Part 3] Paradox Winner: {winner.claim_id} (W={winner.epistemic_weight:.4f}) "
        f"vs {ranked[1].claim_id} (W={ranked[1].epistemic_weight:.4f})"
    )
    print("[PASS] Part 3 TorchTPUHBMIndexer & EpistemicContradictionResolver verified.")


if __name__ == "__main__":
    run_self_test()
