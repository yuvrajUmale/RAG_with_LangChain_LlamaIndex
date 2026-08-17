"""FastAPI serving layer for the RAG pipeline."""

import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.logging_config import configure_logging
from src.retrieval.query_engine import answer_question

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Production API",
    description="Local, free-stack RAG over a Wikipedia corpus (LangChain ingestion + LlamaIndex retrieval + Chroma + Ollama).",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceResponse(BaseModel):
    title: str
    source_file: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        result = answer_question(request.question, top_k=request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Internal error answering question")

    return QueryResponse(
        answer=result.answer,
        sources=[
            SourceResponse(
                title=s.title, source_file=s.source_file, score=s.score, text=s.text
            )
            for s in result.sources
        ],
    )
