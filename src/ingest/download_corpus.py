"""Downloads a corpus of 500+ real documents from Wikipedia via the Hugging
Face `datasets-server` REST API, reading directly from the `wikimedia/wikipedia`
dataset (English, 2023-11-01 dump).

This avoids scraping `en.wikipedia.org` directly (which throttles anonymous
traffic hard and wastes most requests on stub/redirect pages with near-empty
text) — the HF dataset already contains only full article bodies, and the
datasets-server REST API needs no API key and no local `datasets` install.

Random offsets across the ~6.4M-row dataset give topic diversity, since rows
are stored in a roughly alphabetical/id order and a single contiguous window
would otherwise yield near-duplicate topics.
"""

import logging
import random
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import settings

logger = logging.getLogger(__name__)

DATASETS_SERVER = "https://datasets-server.huggingface.co"
DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.en"
SPLIT = "train"
FALLBACK_TOTAL_ROWS = 6_407_814  # used only if the /size lookup fails

PAGE_LENGTH = 100  # rows per request (datasets-server's practical page cap)
MAX_ATTEMPTS = 200  # random-offset pages to try before giving up
MAX_RETRIES_PER_REQUEST = 5
MAX_DOCUMENT_WORDS = 3000  # cap very long articles so no single doc dominates the corpus
HEADERS = {"User-Agent": "rag-production-demo/1.0 (educational RAG project)"}


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", title).strip("-").lower()
    return slug[:80] or "untitled"


def _get_total_rows(session: requests.Session) -> int:
    try:
        resp = session.get(
            f"{DATASETS_SERVER}/size",
            params={"dataset": DATASET, "config": CONFIG},
            headers=HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["size"]["config"]["num_rows"]
    except (requests.RequestException, KeyError) as exc:
        logger.warning("Could not fetch dataset size (%s), using fallback constant", exc)
        return FALLBACK_TOTAL_ROWS


def _fetch_rows(session: requests.Session, offset: int) -> list[dict]:
    delay = 2.0
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES_PER_REQUEST + 1):
        try:
            resp = session.get(
                f"{DATASETS_SERVER}/rows",
                params={
                    "dataset": DATASET,
                    "config": CONFIG,
                    "split": SPLIT,
                    "offset": offset,
                    "length": PAGE_LENGTH,
                },
                headers=HEADERS,
                timeout=30,
            )
            resp.raise_for_status()
            return [r["row"] for r in resp.json().get("rows", [])]
        except requests.RequestException as exc:
            last_exc = exc
            logger.warning(
                "Row fetch failed at offset %d (%s), retrying in %.1fs (attempt %d/%d)",
                offset, exc, delay, attempt, MAX_RETRIES_PER_REQUEST,
            )
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise RuntimeError(f"Exceeded {MAX_RETRIES_PER_REQUEST} retries at offset {offset}") from last_exc


def download_corpus(
    target_count: int | None = None,
    min_words: int | None = None,
    out_dir: Path | None = None,
) -> int:
    """Downloads documents until `target_count` valid docs are saved. Returns count saved."""
    target_count = target_count or settings.target_document_count
    min_words = min_words or settings.min_document_words
    out_dir = out_dir or settings.raw_docs_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    total_rows = _get_total_rows(session)
    max_offset = max(total_rows - PAGE_LENGTH, 0)

    seen_ids: set[str] = set()
    saved = 0

    with tqdm(total=target_count, desc="Downloading Wikipedia articles") as pbar:
        for _ in range(MAX_ATTEMPTS):
            if saved >= target_count:
                break

            offset = random.randint(0, max_offset)
            try:
                rows = _fetch_rows(session, offset)
            except RuntimeError as exc:
                logger.error("Skipping offset %d: %s", offset, exc)
                continue

            for row in rows:
                if saved >= target_count:
                    break

                row_id = row.get("id")
                title = (row.get("title") or "").strip()
                text = (row.get("text") or "").strip()
                if not row_id or row_id in seen_ids or not title or not text:
                    continue
                seen_ids.add(row_id)

                words = text.split()
                if len(words) < min_words:
                    continue
                if len(words) > MAX_DOCUMENT_WORDS:
                    text = " ".join(words[:MAX_DOCUMENT_WORDS])

                filename = f"{row_id}_{_slugify(title)}.txt"
                (out_dir / filename).write_text(f"Title: {title}\n\n{text}", encoding="utf-8")
                saved += 1
                pbar.update(1)

    if saved < target_count:
        logger.warning(
            "Only found %d/%d qualifying documents after %d attempts",
            saved, target_count, MAX_ATTEMPTS,
        )
    logger.info("Saved %d documents to %s", saved, out_dir)
    return saved


if __name__ == "__main__":
    from src.logging_config import configure_logging

    configure_logging()
    download_corpus()
