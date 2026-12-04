from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airline_rag.answer import FALLBACK, AnswerEngine
from airline_rag.chunking import load_chunks, slugify
from airline_rag.retrieval import HybridRetriever
from airline_rag.text import tokenize

POLICIES = Path(__file__).resolve().parents[1] / "data" / "policies"


@pytest.fixture(scope="module")
def chunks():
    return load_chunks(POLICIES)


@pytest.fixture(scope="module")
def retriever(chunks):
    return HybridRetriever(chunks)


@pytest.fixture(scope="module")
def engine(retriever):
    return AnswerEngine(retriever)


def test_slugify():
    assert (
        slugify("Free cancellation within 24 hours")
        == "free-cancellation-within-24-hours"
    )


def test_chunks_have_unique_ids_and_text(chunks):
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)) >= 35
    assert all(c.text and c.title for c in chunks)


def test_tokenizer_normalises_domain_words():
    assert tokenize("My luggage") == tokenize("my baggage")
    assert "the" not in tokenize("the baggage")


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "How many kilos can I check in on an international economy ticket?",
            "baggage::checked-baggage-allowance",
        ),
        (
            "How long until a refund reaches my bKash?",
            "refunds::refund-processing-time",
        ),
        (
            "I am 30 weeks pregnant, can I fly?",
            "special_assistance::pregnant-passengers",
        ),
        ("When do my points expire?", "loyalty::miles-expiry"),
    ],
)
@pytest.mark.parametrize("mode", ["bm25", "lsa", "hybrid"])
def test_known_questions_found_in_top3(retriever, question, expected, mode):
    ranked_ids = [hit.chunk.id for hit in retriever.search(question, k=3, mode=mode)]
    assert expected in ranked_ids


def test_unknown_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("anything", mode="nope")


def test_answer_is_grounded_and_cited(engine):
    answer = engine.answer("How early does the gate shut?")
    assert answer.confident
    assert "20 minutes" in answer.text
    assert answer.sources[0]["id"] == "checkin::boarding-gate-closing-time"


@pytest.mark.parametrize(
    "question",
    [
        "Tell me a joke",
        "What is the capital of France?",
        "Who won the cricket match yesterday?",
    ],
)
def test_out_of_scope_abstains(engine, question):
    answer = engine.answer(question)
    assert not answer.confident
    assert answer.text == FALLBACK
    assert answer.sources == []


def test_api_health_and_ask():
    from airline_rag.api import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    response = client.post(
        "/ask",
        json={"question": "Is it cheaper to pay for extra weight online?"},
    )
    assert response.status_code == 200
    assert response.json()["confident"]
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_frontend_and_api_docs_are_served():
    from airline_rag.api import app

    client = TestClient(app)
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert '<html lang="en">' in home.text
    assert "Airline Support Assistant" in home.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize(
    "question",
    [
        "How to many bag i can takle?",
        "How many bags can I take?",
        "How much baggage can I take?",
    ],
)
def test_baggage_count_questions_find_cabin_allowance(engine, question):
    answer = engine.answer(question)
    assert answer.confident
    assert "one cabin bag" in answer.text
    assert answer.sources[0]["id"] == "baggage::cabin-baggage-allowance"


def test_api_key_enforced(monkeypatch):
    from airline_rag.api import app

    monkeypatch.setenv("AIRLINE_RAG_API_KEY", "secret")
    client = TestClient(app)
    body = {"question": "When can I check in online?"}
    assert client.post("/ask", json=body).status_code == 401
    response = client.post(
        "/ask",
        json=body,
        headers={"X-API-Key": "secret"},
    )
    assert response.status_code == 200
