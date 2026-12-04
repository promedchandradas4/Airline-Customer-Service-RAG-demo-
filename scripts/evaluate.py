"""Evaluate retrieval (hit@k, MRR, nDCG@5) and the abstain guardrail.

Confidence thresholds are chosen on the dev split only; every number reported in the README
comes from the held-out test split.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airline_rag.answer import AnswerEngine  # noqa: E402
from airline_rag.chunking import load_chunks  # noqa: E402
from airline_rag.retrieval import HybridRetriever  # noqa: E402

questions = json.loads((ROOT / "eval" / "questions.json").read_text())
retriever = HybridRetriever(load_chunks(ROOT / "data" / "policies"))


def retrieval_metrics(items, mode):
    hit_at_1 = hit_at_3 = mean_reciprocal_rank = ndcg_at_5 = 0.0
    for item in items:
        ranked_ids = [
            hit.chunk.id
            for hit in retriever.search(item["question"], k=5, mode=mode)
        ]
        expected_id = item["expected"]
        if expected_id in ranked_ids:
            rank = ranked_ids.index(expected_id) + 1
            mean_reciprocal_rank += 1 / rank
            ndcg_at_5 += 1 / math.log2(rank + 1)  # There is one relevant chunk.
            hit_at_1 += rank == 1
            hit_at_3 += rank <= 3

    item_count = len(items)
    return {
        "n": item_count,
        "hit@1": hit_at_1 / item_count,
        "hit@3": hit_at_3 / item_count,
        "MRR": mean_reciprocal_rank / item_count,
        "nDCG@5": ndcg_at_5 / item_count,
    }


def guardrail_metrics(items, engine):
    """Answered-correctly = in-scope question answered with the right source;
    abstained = out-of-scope question correctly refused."""
    in_scope_items = [item for item in items if item["expected"]]
    out_of_scope_items = [item for item in items if not item["expected"]]
    answered_correctly = 0
    wrongly_refused = 0
    for item in in_scope_items:
        answer = engine.answer(item["question"])
        if not answer.confident:
            wrongly_refused += 1
        elif answer.sources and answer.sources[0]["id"] == item["expected"]:
            answered_correctly += 1

    correctly_refused = sum(
        not engine.answer(item["question"]).confident
        for item in out_of_scope_items
    )
    return {
        "in_scope": len(in_scope_items),
        "answered_correctly": answered_correctly,
        "wrongly_refused": wrongly_refused,
        "out_of_scope": len(out_of_scope_items),
        "correctly_refused": correctly_refused,
    }


dev = [q for q in questions if q["split"] == "dev"]
test = [q for q in questions if q["split"] == "test"]
fresh = [q for q in questions if q["split"] == "fresh"]

# Choose guardrail thresholds on dev: maximise correct answers and refusals.
best = None
threshold_options = itertools.product(
    [0.2, 0.3, 0.4, 0.5, 0.6],
    [0.05, 0.1, 0.15, 0.2, 0.3],
    [0.0, 1.0, 2.0, 3.0, 4.0],
)
for minimum_coverage, minimum_lsa, minimum_bm25 in threshold_options:
    engine = AnswerEngine(
        retriever,
        min_coverage=minimum_coverage,
        min_lsa=minimum_lsa,
        min_bm25=minimum_bm25,
    )
    metrics = guardrail_metrics(dev, engine)
    score = metrics["answered_correctly"] + metrics["correctly_refused"]
    if best is None or score > best[0]:
        best = (score, minimum_coverage, minimum_lsa, minimum_bm25)
_, minimum_coverage, minimum_lsa, minimum_bm25 = best
engine = AnswerEngine(
    retriever,
    min_coverage=minimum_coverage,
    min_lsa=minimum_lsa,
    min_bm25=minimum_bm25,
)

results = {
    "thresholds_chosen_on_dev": {
        "min_coverage": minimum_coverage,
        "min_lsa": minimum_lsa,
        "min_bm25": minimum_bm25,
    },
    "retrieval_test_split": {
        mode: retrieval_metrics(
            [item for item in test if item["expected"]],
            mode,
        )
        for mode in ("bm25", "lsa", "hybrid")
    },
    "guardrail_test_split": guardrail_metrics(test, engine),
    "guardrail_dev_split": guardrail_metrics(dev, engine),
    "retrieval_fresh_split": {
        mode: retrieval_metrics(
            [item for item in fresh if item["expected"]],
            mode,
        )
        for mode in ("bm25", "lsa", "hybrid")
    },
    "guardrail_fresh_split": guardrail_metrics(fresh, engine),
}
(ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=1))
print(json.dumps(results, indent=1))

print("\nMisses on test + fresh (hybrid, top-1):")
for item in test + fresh:
    if item["expected"]:
        top_id = retriever.search(item["question"], k=1)[0].chunk.id
        if top_id != item["expected"]:
            print(
                f"  {item['question']!r}\n"
                f"     expected {item['expected']}  got {top_id}"
            )
