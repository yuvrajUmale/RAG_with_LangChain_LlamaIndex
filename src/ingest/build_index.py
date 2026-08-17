"""Ingestion pipeline: raw .txt files -> word-based chunks -> Chroma vector store.

Embeddings run locally via sentence-transformers (langchain-huggingface), so
this has no API cost and no external dependency beyond the model download.
"""

import logging

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import settings
from src.ingest.chunker import chunk_documents

logger = logging.getLogger(__name__)

_EMBEDDINGS: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Singleton so ingestion and any in-process querying share one loaded model."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
    return _EMBEDDINGS


def load_raw_documents():
    loader = DirectoryLoader(
        str(settings.raw_docs_dir),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()
    for doc in docs:
        first_line = doc.page_content.split("\n", 1)[0]
        doc.metadata["title"] = first_line.removeprefix("Title:").strip()
    return docs


def build_index(batch_size: int = 128) -> int:
    """Loads raw docs, chunks them by word count, and (re)builds the Chroma collection.

    Returns the number of chunks written.
    """
    documents = load_raw_documents()
    if not documents:
        raise RuntimeError(
            f"No documents found in {settings.raw_docs_dir}. Run the downloader first."
        )
    logger.info("Loaded %d raw documents", len(documents))

    chunks = chunk_documents(documents)
    logger.info(
        "Split into %d chunks (~%d words/chunk, %d overlap)",
        len(chunks), settings.chunk_size_words, settings.chunk_overlap_words,
    )

    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_persist_dir),
    )

    # Rebuild clean each run so re-ingestion doesn't duplicate chunks.
    existing_ids = vectorstore.get()["ids"]
    if existing_ids:
        vectorstore.delete(ids=existing_ids)
        logger.info("Cleared %d existing chunks before re-ingesting", len(existing_ids))

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectorstore.add_documents(batch)
        logger.info("Embedded + stored chunks %d-%d/%d", i, i + len(batch), len(chunks))

    logger.info("Index build complete: %d chunks in collection '%s'",
                len(chunks), settings.chroma_collection_name)
    return len(chunks)


if __name__ == "__main__":
    from src.logging_config import configure_logging

    configure_logging()
    build_index()
