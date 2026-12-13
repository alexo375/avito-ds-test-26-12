import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from tqdm.auto import tqdm


class TitleEmbeddingCache:
    """Store normalized float32 title embeddings with a fixed encoder identity."""

    def __init__(self, path: Path, identity: dict[str, Any]) -> None:
        self.path = path
        if not all(identity.get(key) for key in ("model", "revision")) or "prefix" not in identity:
            raise ValueError("Cache identity must include model, revision and prefix")
        self._prefix = identity["prefix"]
        self.identity = json.dumps(identity, sort_keys=True, ensure_ascii=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS embeddings "
                "(title TEXT PRIMARY KEY, vector BLOB NOT NULL)"
            )
            row = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if row is not None and row[0] != self.identity:
                raise ValueError("Embedding cache identity does not match encoder settings")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (self.identity,))

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    def encode_missing(
        self, titles: pl.Series, encoder: Any, *, prefix: str, batch_size: int, chunk_size: int
    ) -> tuple[int, int]:
        """Encode unique missing titles in committed chunks and return hit/miss counts."""
        if prefix != self._prefix:
            raise ValueError("Prefix does not match cache identity")
        if batch_size < 1 or chunk_size < 1:
            raise ValueError("Batch and chunk sizes must be positive")
        unique = titles.fill_null("").unique().sort().to_list()
        hits = 0
        written = 0
        with (
            self._connect() as db,
            tqdm(total=len(unique), desc="Заголовки", unit="шт") as progress,
        ):
            for start in range(0, len(unique), chunk_size):
                chunk = unique[start : start + chunk_size]
                existing = {
                    row[0]
                    for row in db.execute(
                        "SELECT title FROM embeddings "
                        "WHERE title IN (SELECT value FROM json_each(?))",
                        (json.dumps(chunk, ensure_ascii=False),),
                    )
                }
                missing = [title for title in chunk if title not in existing]
                hits += len(existing)
                if missing:
                    vectors = np.asarray(
                        encoder.encode(
                            [prefix + t for t in missing],
                            batch_size=batch_size,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        ),
                        dtype=np.float32,
                    )
                    if (
                        vectors.ndim != 2
                        or vectors.shape[0] != len(missing)
                        or not np.isfinite(vectors).all()
                    ):
                        raise ValueError("Invalid encoder output")
                    dimension = db.execute(
                        "SELECT value FROM metadata WHERE key='dimension'"
                    ).fetchone()
                    if dimension is not None and int(dimension[0]) != vectors.shape[1]:
                        raise ValueError("Encoder dimension differs from cached vectors")
                    with db:
                        db.execute(
                            "INSERT OR IGNORE INTO metadata VALUES ('dimension', ?)",
                            (str(vectors.shape[1]),),
                        )
                        db.executemany(
                            "INSERT OR IGNORE INTO embeddings VALUES (?, ?)",
                            (
                                (title, vector.tobytes())
                                for title, vector in zip(missing, vectors, strict=True)
                            ),
                        )
                    written += len(missing)
                progress.update(len(chunk))
                progress.set_postfix({"кеш": hits, "вычислено": written}, refresh=True)
        return hits, written

    def batches(
        self, titles: pl.Series, chunk_size: int = 1024
    ) -> Iterator[tuple[list[str], np.ndarray]]:
        """Read requested vectors in order; fail if a title is absent."""
        if chunk_size < 1:
            raise ValueError("Chunk size must be positive")
        values = titles.fill_null("").to_list()
        with self._connect() as db:
            dimension = db.execute("SELECT value FROM metadata WHERE key='dimension'").fetchone()
            if dimension is None:
                raise ValueError("Embedding cache is empty")
            for start in range(0, len(values), chunk_size):
                chunk = values[start : start + chunk_size]
                found = dict(
                    db.execute(
                        "SELECT title, vector FROM embeddings "
                        "WHERE title IN (SELECT value FROM json_each(?))",
                        (json.dumps(chunk, ensure_ascii=False),),
                    )
                )
                if any(title not in found for title in chunk):
                    raise ValueError("Embedding cache is missing requested titles")
                vectors = np.stack(
                    [np.frombuffer(found[title], dtype=np.float32) for title in chunk]
                )
                if vectors.shape[1] != int(dimension[0]) or not np.isfinite(vectors).all():
                    raise ValueError("Embedding cache contains invalid vectors")
                yield chunk, vectors
