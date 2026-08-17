"""Query/answer layer: LlamaIndex VectorStoreIndex over the same Chroma
collection the LangChain ingestion pipeline wrote to, generating answers with
a local Ollama model. Embeddings use the identical model as ingestion so
query vectors land in the same space as the stored chunks.
"""

import logging
from dataclasses import dataclass

import chromadb
from huggingface_hub import constants as hf_constants
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.base.response.schema import RESPONSE_TYPE
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings

logger = logging.getLogger(__name__)

_INDEX: VectorStoreIndex | None = None


@dataclass
class SourceChunk:
    text: str
    score: float
    title: str
    source_file: str


@dataclass
class RAGAnswer:
    answer: str
    sources: list[SourceChunk]


def _configure_llama_index_settings() -> None:
    # llama-index's HuggingFaceEmbedding defaults to its own cache dir
    # (platformdirs "llama_index"), separate from the shared HF hub cache
    # LangChain's HuggingFaceEmbeddings already populated during ingestion.
    # Point it at the same cache explicitly so it reuses that download.
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=settings.embedding_model_name,
        cache_folder=hf_constants.HF_HUB_CACHE,
    )
    Settings.llm = Ollama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
    )


def _get_index() -> VectorStoreIndex:
    """Builds (and caches) the LlamaIndex index over the persisted Chroma store.

    This is the expensive part (loads the embedding model + Chroma client), so
    it's cached independently of per-query settings like top_k.
    """
    global _INDEX
    if _INDEX is not None:
        return _INDEX

    _configure_llama_index_settings()

    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    try:
        collection = client.get_collection(settings.chroma_collection_name)
    except ValueError as exc:
        raise RuntimeError(
            f"Collection '{settings.chroma_collection_name}' not found in "
            f"{settings.chroma_persist_dir}. Run ingestion (build_index) first."
        ) from exc

    if collection.count() == 0:
        raise RuntimeError("Vector store collection is empty. Run ingestion first.")

    vector_store = ChromaVectorStore(chroma_collection=collection)
    _INDEX = VectorStoreIndex.from_vector_store(vector_store)
    logger.info("Index ready (%d chunks in collection)", collection.count())
    return _INDEX


def get_query_engine(top_k: int | None = None):
    index = _get_index()
    return index.as_query_engine(
        similarity_top_k=top_k or settings.retrieval_top_k,
        response_mode="compact",
    )


def _to_rag_answer(response: RESPONSE_TYPE) -> RAGAnswer:
    sources = [
        SourceChunk(
            text=node.node.get_content()[:400],
            score=float(node.score or 0.0),
            title=node.node.metadata.get("title", "unknown"),
            source_file=node.node.metadata.get("source", "unknown"),
        )
        for node in response.source_nodes
    ]
    return RAGAnswer(answer=str(response), sources=sources)


def answer_question(question: str, top_k: int | None = None) -> RAGAnswer:
    engine = get_query_engine(top_k=top_k)
    response = engine.query(question)
    return _to_rag_answer(response)
