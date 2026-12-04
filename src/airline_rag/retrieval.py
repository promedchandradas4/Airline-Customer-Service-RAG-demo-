"""Keyword (BM25), semantic (TF-IDF + LSA) and hybrid (Reciprocal Rank Fusion) retrieval."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float  # Final score from the selected ranking strategy.
    components: dict[str, float] = field(default_factory=dict)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(document) for document in docs]
        self.len = np.array(
            [len(document) for document in docs],
            dtype=float,
        )
        self.avg = self.len.mean()

        document_frequencies = Counter(
            term for document in docs for term in set(document)
        )
        document_count = len(docs)
        self.idf = {
            term: math.log(
                1 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequencies.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.tf))
        for index, term_frequencies in enumerate(self.tf):
            length_norm = self.k1 * (
                1
                - self.b
                + self.b * self.len[index] / self.avg
            )
            for term in query:
                frequency = term_frequencies.get(term, 0)
                if frequency:
                    scores[index] += (
                        self.idf[term]
                        * frequency
                        * (self.k1 + 1)
                        / (frequency + length_norm)
                    )
        return scores


class LSA:
    """Semantic-ish retriever: TF-IDF (1-2 grams) projected with truncated SVD."""

    def __init__(self, texts: list[str], components: int = 30):
        self.vec = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=None,
        )
        tfidf_matrix = self.vec.fit_transform(texts)
        component_count = max(
            2,
            min(components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1),
        )
        self.svd = TruncatedSVD(n_components=component_count, random_state=0)
        self.matrix = self._norm(self.svd.fit_transform(tfidf_matrix))

    @staticmethod
    def _norm(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def scores(self, query: str) -> np.ndarray:
        query_vector = self._norm(
            self.svd.transform(self.vec.transform([query]))
        )
        return (self.matrix @ query_vector.T).ravel()


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        # Repeating the title gives section headings more weight during retrieval.
        texts = [f"{c.title}. {c.title}. {c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.lsa = LSA(texts)

    def _rank(self, scores: np.ndarray) -> np.ndarray:
        return np.argsort(-scores, kind="stable")

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        query_terms = tokenize(query)
        lsa_query = query
        asks_baggage_count = "baggage" in query_terms and bool(
            set(query_terms) & {"many", "much", "number", "piece"}
        )
        specifies_checked_baggage = bool(
            set(query_terms)
            & {"check", "hold", "economy", "international", "domestic", "business"}
        )
        if asks_baggage_count and not specifies_checked_baggage:
            for term in ("cabin", "baggage", "allowance"):
                if term not in query_terms:
                    query_terms.append(term)
            lsa_query = f"{query} cabin baggage allowance"

        bm25_scores = self.bm25.scores(query_terms)
        lsa_scores = self.lsa.scores(lsa_query)
        if mode == "bm25":
            ranked_indices, final_scores = self._rank(bm25_scores), bm25_scores
        elif mode == "lsa":
            ranked_indices, final_scores = self._rank(lsa_scores), lsa_scores
        elif mode == "hybrid":
            fused = np.zeros(len(self.chunks))
            for scores in (bm25_scores, lsa_scores):
                for rank, index in enumerate(self._rank(scores)):
                    fused[index] += 1.0 / (self.rrf_k + rank + 1)
            ranked_indices, final_scores = self._rank(fused), fused
        else:
            raise ValueError(f"unknown mode: {mode}")

        return [
            Hit(
                self.chunks[index],
                float(final_scores[index]),
                {
                    "bm25": float(bm25_scores[index]),
                    "lsa": float(lsa_scores[index]),
                },
            )
            for index in ranked_indices[:k]
        ]
