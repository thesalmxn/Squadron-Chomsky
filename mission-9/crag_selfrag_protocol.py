"""
Mission 09 - Part 2: Corrective RAG (CRAG) & Self-RAG Reflection Engine
Squadron Chomsky | USSE Noosphere Subsystem 09 (SEC-09-LMC)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    score: float
    source_era: int = 2026


@dataclass
class CRAGActionResult:
    action_label: str
    directive: str
    max_score: float
    refined_strips: List[str] = field(default_factory=list)
    reformulated_query: str | None = None


@dataclass
class CandidateBeam:
    beam_id: str
    response_text: str
    log_prob: float
    isrel_score: float
    issup_score: float
    isuse_score: float
    total_score: float = 0.0


class CRAGEvaluator:
    """
    Corrective RAG tri-band evaluator with Decompose-then-Recompose
    sentence strip filtering and LMC relay query reformulation.
    """

    def __init__(self, alpha_upper: float = 0.72, alpha_lower: float = 0.38) -> None:
        if not (0.0 < alpha_lower < alpha_upper < 1.0):
            raise ValueError("Thresholds must satisfy 0 < alpha_lower < alpha_upper < 1.")
        self.alpha_upper = alpha_upper
        self.alpha_lower = alpha_lower

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        stopwords = {
            "the", "a", "an", "of", "in", "to", "for", "and", "or",
            "is", "was", "are", "were", "with", "on", "at", "by", "from",
        }
        tokens = set(re.findall(r"[a-z0-9\-°]+", text.lower()))
        return tokens - stopwords

    def decompose_and_filter_strips(
        self, doc_text: str, query: str, min_overlap: float = 0.20
    ) -> List[str]:
        """
        Split retrieved document text into atomic sentence strips and prune
        irrelevant sentences whose query-token recall falls below min_overlap.
        """
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", doc_text.strip())
            if s.strip()
        ]
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return sentences

        kept_strips: List[str] = []
        for sent in sentences:
            s_tokens = self._tokenize(sent)
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / len(q_tokens)
            if overlap >= min_overlap:
                kept_strips.append(sent)
        return kept_strips

    def reformulate_for_lmc_relay(self, query: str) -> str:
        """
        Extract key entities/keywords and build a crisp LMC external relay query.
        """
        keywords = sorted(self._tokenize(query))
        core_terms = " ".join(keywords[:8])
        return f"LMC-RELAY QUERY: verified post-1987 telemetry {core_terms}"

    def evaluate_and_action(
        self, query: str, retrieved_chunks: List[RetrievedChunk]
    ) -> CRAGActionResult:
        """
        Tri-band CRAG decision rule:
          - max_i s_i >= alpha_upper (0.72) -> CORRECT: Decompose & Strip-Filter
          - alpha_lower <= max_i s_i < alpha_upper -> AMBIGUOUS: Local Strips + Relay Reformulation
          - max_i s_i < alpha_lower (0.38) -> INCORRECT: Discard Local + LMC Relay Search
        """
        if not retrieved_chunks:
            return CRAGActionResult(
                action_label="INCORRECT",
                directive="Discard Local + LMC Relay Search",
                max_score=0.0,
                refined_strips=[],
                reformulated_query=self.reformulate_for_lmc_relay(query),
            )

        max_score = max(c.score for c in retrieved_chunks)

        if max_score >= self.alpha_upper:
            strips: List[str] = []
            for chunk in retrieved_chunks:
                if chunk.score >= self.alpha_lower:
                    strips.extend(self.decompose_and_filter_strips(chunk.text, query))
            return CRAGActionResult(
                action_label="CORRECT",
                directive="Decompose & Strip-Filter",
                max_score=round(max_score, 4),
                refined_strips=strips,
                reformulated_query=None,
            )

        if max_score >= self.alpha_lower:
            strips = []
            for chunk in retrieved_chunks:
                if chunk.score >= self.alpha_lower:
                    strips.extend(
                        self.decompose_and_filter_strips(chunk.text, query, min_overlap=0.15)
                    )
            return CRAGActionResult(
                action_label="AMBIGUOUS",
                directive="Local Strips + Relay Reformulation",
                max_score=round(max_score, 4),
                refined_strips=strips,
                reformulated_query=self.reformulate_for_lmc_relay(query),
            )

        return CRAGActionResult(
            action_label="INCORRECT",
            directive="Discard Local + LMC Relay Search",
            max_score=round(max_score, 4),
            refined_strips=[],
            reformulated_query=self.reformulate_for_lmc_relay(query),
        )


class SelfRAGCritiqueScorer:
    """
    Ranks candidate generation beams using Self-RAG reflection tokens:
      Score(y) = log P(y | x, D) + w_rel * S([ISREL]) + w_sup * S([ISSUP]) + w_use * S([ISUSE])
    """

    def __init__(
        self, w_rel: float = 0.80, w_sup: float = 1.20, w_use: float = 0.60
    ) -> None:
        self.w_rel = w_rel
        self.w_sup = w_sup
        self.w_use = w_use

    def score_candidate_beam(self, beam: CandidateBeam) -> float:
        score = (
            beam.log_prob
            + self.w_rel * beam.isrel_score
            + self.w_sup * beam.issup_score
            + self.w_use * beam.isuse_score
        )
        beam.total_score = round(score, 4)
        return beam.total_score

    def rank_beams(self, beams: List[CandidateBeam]) -> List[CandidateBeam]:
        for b in beams:
            self.score_candidate_beam(b)
        return sorted(beams, key=lambda b: b.total_score, reverse=True)


def run_self_test() -> None:
    evaluator = CRAGEvaluator(alpha_upper=0.72, alpha_lower=0.38)
    query = "What happened to progenitor Sanduleak -69° 202 during SN 1987A?"

    high_chunks = [
        RetrievedChunk(
            doc_id="LMC-87A-01",
            text=(
                "Canteen rations in Sector 09 are stocked until stardate 4412. "
                "Sanduleak -69° 202 was a blue supergiant star in the Large Magellanic Cloud. "
                "On February 23, 1987, Sanduleak -69° 202 underwent core-collapse to produce SN 1987A."
            ),
            score=0.86,
        )
    ]
    res_correct = evaluator.evaluate_and_action(query, high_chunks)
    assert res_correct.action_label == "CORRECT"
    assert len(res_correct.refined_strips) == 2
    assert all("Canteen" not in s for s in res_correct.refined_strips)

    mid_chunks = [
        RetrievedChunk(
            doc_id="LMC-CAT-44",
            text="Sanduleak -69° 202 is cataloged near the Tarantula Nebula.",
            score=0.54,
        )
    ]
    res_ambig = evaluator.evaluate_and_action(query, mid_chunks)
    assert res_ambig.action_label == "AMBIGUOUS"
    assert res_ambig.reformulated_query is not None

    low_chunks = [RetrievedChunk(doc_id="NOISE-99", text="Solar wind telemetry nominal.", score=0.19)]
    res_inc = evaluator.evaluate_and_action(query, low_chunks)
    assert res_inc.action_label == "INCORRECT"
    assert res_inc.refined_strips == []

    scorer = SelfRAGCritiqueScorer(w_rel=0.80, w_sup=1.20, w_use=0.60)
    beams = [
        CandidateBeam(
            beam_id="beam_hallucinated",
            response_text="Sanduleak -69° 202 remains an intact blue supergiant.",
            log_prob=-0.45,
            isrel_score=0.90,
            issup_score=0.05,
            isuse_score=0.40,
        ),
        CandidateBeam(
            beam_id="beam_grounded",
            response_text="Sanduleak -69° 202 collapsed on Feb 23, 1987, forming SN 1987A.",
            log_prob=-0.62,
            isrel_score=0.95,
            issup_score=0.98,
            isuse_score=0.92,
        ),
    ]
    ranked = scorer.rank_beams(beams)
    assert ranked[0].beam_id == "beam_grounded"

    print(
        f"[Part 2] CRAG Actions -> CORRECT: {len(res_correct.refined_strips)} strips | "
        f"AMBIGUOUS: {res_ambig.reformulated_query} | INCORRECT: discarded"
    )
    print(
        f"[Part 2] Self-RAG Top Beam: {ranked[0].beam_id} "
        f"(Score={ranked[0].total_score:.4f} vs {ranked[1].total_score:.4f})"
    )
    print("[PASS] Part 2 CRAGEvaluator & SelfRAGCritiqueScorer verified.")


if __name__ == "__main__":
    run_self_test()
