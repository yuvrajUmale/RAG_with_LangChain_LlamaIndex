# rag-production

A production-shaped RAG pipeline over a 500+ document Wikipedia corpus, built
on an entirely local/free stack — no API keys required.

## Stack

| Layer          | Choice                                                        |
|----------------|-----------------------------------------------------------------|
| Ingestion      | LangChain (`DirectoryLoader`, `RecursiveCharacterTextSplitter`) |
| Chunking       | Word-count based (300 words, 50-word overlap), not line-based   |
| Vector store   | ChromaDB (persistent, embedded — no server to run)               |
| Embeddings     | `sentence-transformers/all-MiniLM-L6-v2` (local, free)          |
| Retrieval/QE   | LlamaIndex `VectorStoreIndex` over the same Chroma collection    |
| Generation     | Ollama `llama3.2:3b` (local, free)                               |
| Serving        | FastAPI (`/query`) + Typer CLI                                   |

LangChain owns ingestion (loading + word-based chunking + writing to Chroma).
LlamaIndex owns retrieval (wraps that same Chroma collection as a
`ChromaVectorStore` and builds the query engine). Both frameworks read/write
the identical Chroma collection, using the identical embedding model, so
vectors from one are meaningful to the other.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env        # defaults work out of the box
```

Requires a running local Ollama with the model pulled:

```bash
ollama pull llama3.2:3b
```

## Usage

```bash
# 1. Download 500+ Wikipedia documents + build the Chroma index
python -m src.cli ingest

# 2. Ask a question from the CLI
python -m src.cli query "What is photosynthesis?"

# 3. Or start an interactive chat loop
python -m src.cli chat

# 4. Or serve it over HTTP
uvicorn src.api.main:app --reload
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d "{\"question\": \"What is photosynthesis?\"}"
```

`ingest` can also be run as two separate steps: `download` then `build-index`
(useful if you want to re-chunk/re-embed without re-downloading).

## Tests

```bash
pytest
```

## Docker

The API container expects Ollama running on the *host*, reached via
`host.docker.internal`. Build the index locally first (`chroma_db/` is baked
into the image):

```bash
docker build -t rag-production .
docker run -p 8000:8000 rag-production
```

## Project layout

```
src/
  config.py              # pydantic-settings, reads .env
  logging_config.py      # console + rotating file logging
  cli.py                 # typer CLI: download / build-index / ingest / query / chat
  ingest/
    download_corpus.py   # Wikipedia API -> data/raw/*.txt (500+ docs)
    chunker.py            # word-based RecursiveCharacterTextSplitter
    build_index.py        # LangChain -> Chroma (embeds + persists)
  retrieval/
    query_engine.py       # LlamaIndex VectorStoreIndex + Ollama -> answer_question()
  api/
    main.py                # FastAPI /query, /health
tests/
  test_chunker.py
```

## Design notes

- **Why word-based chunking, not lines:** raw documents are prose paragraphs,
  not line-oriented data — splitting by newline would produce wildly uneven,
  often single-sentence chunks. `RecursiveCharacterTextSplitter` with a
  word-counting `length_function` and paragraph/sentence-first separators
  gives ~300-word chunks that only fall back to a mid-word split if no larger
  boundary exists (see `tests/test_chunker.py`).
- **Why rebuild the collection on every `build-index` run:** keeps ingestion
  idempotent — re-running after editing the corpus or chunk-size config never
  leaves stale/duplicate chunks behind.
- **Why the same embedding model on both sides:** LangChain embeds during
  ingestion and LlamaIndex embeds the query at retrieval time; if the models
  differed, the two vector spaces wouldn't be comparable and retrieval would
  silently degrade to near-random.
