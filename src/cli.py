"""Typer CLI: download the corpus, build the index, and query it."""

import logging
import sys

import typer

# Windows consoles default to a legacy codepage (e.g. cp1252) that can't
# encode arbitrary source-document titles (accents, CJK, etc.); force UTF-8
# so printing retrieved sources never crashes the CLI.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.logging_config import configure_logging

app = typer.Typer(add_completion=False, help="Production-style local RAG pipeline.")
logger = logging.getLogger(__name__)


@app.command()
def download(
    target: int = typer.Option(None, help="Number of documents to fetch (default from config)."),
):
    """Download the source corpus from Wikipedia."""
    configure_logging()
    from src.ingest.download_corpus import download_corpus

    count = download_corpus(target_count=target)
    typer.echo(f"Downloaded {count} documents.")


@app.command("build-index")
def build_index_cmd():
    """Chunk downloaded documents and (re)build the Chroma vector index."""
    configure_logging()
    from src.ingest.build_index import build_index

    n_chunks = build_index()
    typer.echo(f"Indexed {n_chunks} chunks.")


@app.command()
def ingest(
    target: int = typer.Option(None, help="Number of documents to fetch (default from config)."),
):
    """Run the full pipeline: download + build-index."""
    configure_logging()
    from src.ingest.build_index import build_index
    from src.ingest.download_corpus import download_corpus

    count = download_corpus(target_count=target)
    typer.echo(f"Downloaded {count} documents.")
    n_chunks = build_index()
    typer.echo(f"Indexed {n_chunks} chunks.")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask the corpus."),
    top_k: int = typer.Option(None, help="Number of chunks to retrieve."),
):
    """Ask a single question and print the answer + sources."""
    configure_logging()
    from src.retrieval.query_engine import answer_question

    result = answer_question(question, top_k=top_k)
    typer.echo(f"\nAnswer:\n{result.answer}\n")
    typer.echo("Sources:")
    for src in result.sources:
        typer.echo(f"  - [{src.score:.3f}] {src.title} ({src.source_file})")


@app.command()
def chat():
    """Interactive question loop against the indexed corpus."""
    configure_logging()
    from src.retrieval.query_engine import answer_question

    typer.echo("RAG chat — type a question, or 'exit' to quit.")
    while True:
        question = typer.prompt(">")
        if question.strip().lower() in {"exit", "quit"}:
            break
        result = answer_question(question)
        typer.echo(f"\n{result.answer}\n")
        for src in result.sources:
            typer.echo(f"  - [{src.score:.3f}] {src.title}")


if __name__ == "__main__":
    app()
