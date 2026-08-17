"""Word-based document chunking.

Splits on paragraph/sentence/word boundaries (never mid-word, never a raw
line-by-line split) and measures chunk size in *word count* rather than
characters, via LangChain's RecursiveCharacterTextSplitter with a custom
length_function.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings


def _word_count(text: str) -> int:
    return len(text.split())


def build_word_splitter(
    chunk_size_words: int | None = None,
    chunk_overlap_words: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """RecursiveCharacterTextSplitter configured to size chunks by word count.

    Separator priority: paragraph -> line -> sentence -> word -> char, so a
    split only falls back to breaking mid-word if no larger boundary fits.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_words or settings.chunk_size_words,
        chunk_overlap=chunk_overlap_words or settings.chunk_overlap_words,
        length_function=_word_count,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Splits documents into word-bounded chunks, preserving/augmenting metadata."""
    splitter = build_word_splitter()
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["word_count"] = _word_count(chunk.page_content)
    return chunks
