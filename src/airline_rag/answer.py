"""Grounded, cited answers with an abstain guardrail for out-of-scope questions."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .retrieval import HybridRetriever, Hit
from .text import tokenize

FALLBACK = (
    "I could not find that in our policy information, so I would rather not guess. "
    "Please contact our call centre for help with this question."
)


@dataclass
class Answer:
    text: str
    confident: bool
    coverage: float
    sources: list[dict]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class AnswerEngine:
    """Extractive answerer: picks the policy sentences that best match the question.

    Confidence combines the share of question content words found in the top chunk
    with its semantic similarity. Thresholds are set on a development split in
    scripts/evaluate.py.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        min_coverage: float = 0.3,
        min_lsa: float = 0.05,
        min_bm25: float = 0.0,
        top_k: int = 3,
    ):
        self.retriever = retriever
        self.min_coverage = min_coverage
        self.min_lsa = min_lsa
        self.min_bm25 = min_bm25
        self.top_k = top_k

    def confidence(self, question: str, hits: list[Hit]) -> tuple[float, float, float]:
        question_tokens = set(tokenize(question))
        if not question_tokens or not hits:
            return 0.0, 0.0, 0.0
        top_hit = hits[0]
        chunk_tokens = set(tokenize(f"{top_hit.chunk.title} {top_hit.chunk.text}"))
        coverage = len(question_tokens & chunk_tokens) / len(question_tokens)
        return (
            coverage,
            top_hit.components["lsa"],
            top_hit.components["bm25"],
        )

    def answer(self, question: str) -> Answer:
        hits = self.retriever.search(question, k=self.top_k)
        coverage, lsa_score, bm25_score = self.confidence(question, hits)
        if (
            coverage < self.min_coverage
            or lsa_score < self.min_lsa
            or bm25_score < self.min_bm25
        ):
            return Answer(FALLBACK, False, coverage, [])

        question_tokens = set(tokenize(question))
        sentences = _sentences(hits[0].chunk.text)
        ranked_sentences = sorted(
            range(len(sentences)),
            key=lambda index: (
                -len(question_tokens & set(tokenize(sentences[index]))),
                index,
            ),
        )
        selected_sentences = sorted(ranked_sentences[:2])
        body = " ".join(sentences[index] for index in selected_sentences)
        sources = [
            {
                "id": hit.chunk.id,
                "document": hit.chunk.doc,
                "section": hit.chunk.title,
            }
            for hit in hits[:1]
        ]
        return Answer(f"{body} [1]", True, coverage, sources)
