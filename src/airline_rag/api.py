"""FastAPI service. Set AIRLINE_RAG_API_KEY to require an X-API-Key header."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answer import AnswerEngine
from .chunking import load_chunks
from .retrieval import HybridRetriever

POLICY_DIR = Path(
    os.environ.get(
        "AIRLINE_RAG_POLICY_DIR",
        Path(__file__).resolve().parents[2] / "data" / "policies",
    )
)

app = FastAPI(title="Airline customer-service RAG (demo, fictional airline)")
_engine = AnswerEngine(HybridRetriever(load_chunks(POLICY_DIR)))
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def check_key(x_api_key: str | None = Header(default=None)) -> None:
    required = os.environ.get("AIRLINE_RAG_API_KEY")
    if required and x_api_key != required:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str | int]:
    return {"status": "ok", "chunks": len(_engine.retriever.chunks)}


@app.post("/ask", dependencies=[Depends(check_key)])
def ask(q: Question) -> dict:
    answer = _engine.answer(q.question)
    return {
        "answer": answer.text,
        "confident": answer.confident,
        "sources": answer.sources,
    }
