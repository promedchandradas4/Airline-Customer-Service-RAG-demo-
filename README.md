# Airline Customer-Service RAG (demo)

A small retrieval-augmented question-answering service for airline customer support.
It answers from policy documents, cites the section it used, and refuses questions it cannot ground.

> **All data is fictional.** The policy documents in `data/policies/` are synthetic and describe an
> imaginary airline. They do not describe any real airline's rules.

## How it works

1. **Chunking** (`chunking.py`): each `## section` of a policy file becomes one chunk with a stable id such as `baggage::cabin-baggage-allowance`.
2. **Retrieval** (`retrieval.py`): BM25 keyword search and TF-IDF + LSA semantic search, fused with Reciprocal Rank Fusion. An airline-vocabulary map (`text.py`) lets "luggage", "bag" and "suitcase" match "baggage".
3. **Answering** (`answer.py`): extractive. It returns the policy sentences that best match the question with a `[1]` citation. A confidence check (query-word coverage, semantic similarity, BM25 score) makes it refuse out-of-scope questions instead of guessing.
4. **Service** (`api.py`): FastAPI with an interactive chat UI at `/`, `POST /ask`, `GET /health`, and optional API-key auth (`AIRLINE_RAG_API_KEY`).

No LLM is called. The answerer is deliberately extractive so every statement is traceable to a policy sentence. `answer.py` is the place to plug in an LLM generator and a neural embedding model.

## Run

```bash
uv sync --inexact                    # installs locked project deps and preserves notebook/kernel packages
uv run --no-sync pytest -q            # 23 tests
uv run --no-sync python scripts/evaluate.py  # writes eval/results.json
uv run --no-sync uvicorn airline_rag.api:app --app-dir src
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How early does the gate shut?"}'
```

Open `http://localhost:8000` for the interactive chat UI, or `http://localhost:8000/docs`
for the API documentation.

In VS Code, the notebook kernel may add Jupyter-only packages to the shared
`.venv`. Use `uv sync --inexact` and `uv run --no-sync` to keep those packages;
an exact sync can try to remove them while the kernel has their files loaded.

## Evaluation

`eval/questions.json` holds 68 questions: 42 in-scope questions labelled with the correct policy section, and 14 out-of-scope questions that should be refused.

- **dev / test**: guardrail thresholds were chosen on dev only.
- **fresh**: 12 in-scope and 4 out-of-scope questions written *after* the vocabulary map was added and never used for tuning. This is the least optimistic number.

| Split (in-scope) | Method | hit@1 | hit@3 | MRR |
|---|---|---|---|---|
| test (n=21) | BM25 | 0.86 | 0.95 | 0.90 |
| test (n=21) | LSA | 0.86 | 0.95 | 0.89 |
| test (n=21) | Hybrid (RRF) | 0.81 | 0.95 | 0.87 |
| fresh (n=12) | BM25 | 0.67 | 0.75 | 0.69 |
| fresh (n=12) | LSA | 0.67 | 0.75 | 0.73 |
| fresh (n=12) | Hybrid (RRF) | 0.67 | 0.75 | 0.71 |

Guardrail (full answer pipeline): on test, 16 of 21 in-scope questions answered with the right source, 1 wrongly refused, 5 of 5 out-of-scope refused. On fresh, 7 of 12 answered correctly, 3 wrongly refused, 3 of 4 out-of-scope refused.

### Honest limitations

- On this small corpus (39 chunks), hybrid fusion did **not** beat the best single retriever. The LSA component is a lightweight stand-in for neural embeddings, which could not be downloaded in the build environment.
- Most fresh-split failures are vocabulary gaps ("food" vs "meal", "bike" vs "bicycle", "move" vs "change"). A neural embedding model is the intended fix.
- The vocabulary map was written after seeing errors on the dev/test questions, so the test numbers are optimistic. Use the fresh numbers.
- The Dockerfile was written but not built in the authoring environment.
