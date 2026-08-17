"""Central configuration, loaded from environment / .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Ollama (local, free LLM inference)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Embeddings — must be identical between ingestion (LangChain) and query (LlamaIndex)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chroma vector store
    chroma_persist_dir: Path = PROJECT_ROOT / "chroma_db"
    chroma_collection_name: str = "rag_production_docs"

    # Corpus
    raw_docs_dir: Path = PROJECT_ROOT / "data" / "raw"
    target_document_count: int = 520
    min_document_words: int = 150

    # Chunking (word-based)
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50

    # Retrieval
    retrieval_top_k: int = 4


settings = Settings()
