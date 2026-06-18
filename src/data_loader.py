"""
data_loader.py — Streams candidates from candidates.jsonl.gz or candidates.jsonl.
Memory-efficient batch loading for the 100K candidate pool.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Generator, Iterator

from loguru import logger


def _open_candidate_file(path: Path):
    """Open a .jsonl or .jsonl.gz file and return a line iterator."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    else:
        return open(path, "r", encoding="utf-8")


def stream_candidates(
    path: str | Path,
    max_candidates: int | None = None,
) -> Generator[dict, None, None]:
    """
    Yield candidate dicts one at a time from a .jsonl or .jsonl.gz file.

    Args:
        path: Path to candidates.jsonl or candidates.jsonl.gz
        max_candidates: If set, stop after yielding this many candidates.

    Yields:
        dict: One candidate record per call.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")

    logger.info(f"Streaming candidates from: {path}")
    count = 0

    with _open_candidate_file(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
                yield candidate
                count += 1
                if max_candidates and count >= max_candidates:
                    break
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed JSON line {count}: {e}")

    logger.info(f"Streamed {count:,} candidates")


def load_all_candidates(
    path: str | Path,
    max_candidates: int | None = None,
) -> list[dict]:
    """
    Load all candidates into memory as a list.
    For 100K candidates this uses ~800MB–1GB RAM — within 16GB limit.

    Args:
        path: Path to candidates.jsonl or candidates.jsonl.gz
        max_candidates: Optional limit.

    Returns:
        list of candidate dicts
    """
    path = Path(path)
    logger.info(f"Loading candidates from: {path}")
    start = time.time()

    candidates = []
    # Handle JSON array format (sample_candidates.json) or JSONL format
    if path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                candidates = data[:max_candidates] if max_candidates else data
                logger.info(f"Loaded {len(candidates):,} candidates from JSON array in {time.time()-start:.1f}s")
                return candidates

    # JSONL / JSONL.GZ
    for candidate in stream_candidates(path, max_candidates):
        candidates.append(candidate)

    elapsed = time.time() - start
    logger.info(f"Loaded {len(candidates):,} candidates in {elapsed:.1f}s")
    return candidates


def load_candidates_batched(
    path: str | Path,
    batch_size: int = 1000,
    max_candidates: int | None = None,
) -> Generator[list[dict], None, None]:
    """
    Yield batches of candidates for memory-efficient processing.

    Args:
        path: Path to candidates file.
        batch_size: Number of candidates per batch.
        max_candidates: Optional limit on total candidates.

    Yields:
        list[dict]: Batch of candidate dicts.
    """
    batch: list[dict] = []
    for candidate in stream_candidates(path, max_candidates):
        batch.append(candidate)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def index_candidates_by_id(candidates: list[dict]) -> dict[str, dict]:
    """Build a lookup dict: candidate_id → candidate dict."""
    return {c["candidate_id"]: c for c in candidates}
