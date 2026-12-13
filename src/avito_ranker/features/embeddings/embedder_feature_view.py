import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Self

import numpy as np
import polars as pl
from numpy.typing import NDArray


class EmbedderFeatureView:
    """Compute cached query-title similarities with a pretrained bi-encoder."""

    CACHE_VERSION = 2

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        cache_dir: Path = Path("data/cache"),
        batch_size: int = 256,
        device: str = "cuda",
        revision: str | None = None,
        query_prefix: str | None = None,
        title_prefix: str | None = None,
        chunk_rows: int = 4096,
    ) -> None:
        if batch_size < 1 or chunk_rows < 1:
            raise ValueError("Embedding batch size and chunk size must be positive.")
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._device = device
        self._revision = revision
        self._query_prefix = (
            query_prefix
            if query_prefix is not None
            else ("query: " if "e5" in model_name.lower() else "")
        )
        self._title_prefix = (
            title_prefix
            if title_prefix is not None
            else ("passage: " if "e5" in model_name.lower() else "")
        )
        self._chunk_rows = chunk_rows
        self._model: Any = None
        self._col_cos = f"emb_{self._short_name()}_cos"
        self._col_dot = f"emb_{self._short_name()}_dot"

    @property
    def name(self) -> str:
        return "embedder"

    @property
    def output_cols(self) -> list[str]:
        return [self._col_cos, self._col_dot]

    def fit(self, df: pl.DataFrame) -> Self:
        """Return this stateless pretrained view."""
        return self

    def __getstate__(self) -> dict[str, Any]:
        """Exclude loaded model weights when serializing fitted feature processing."""
        return {**self.__dict__, "_model": None}

    def set_cache_dir(self, cache_dir: Path) -> None:
        """Set the local cache location used after loading a fitted feature store."""
        self._cache_dir = cache_dir

    def _identity(self) -> bytes:
        packages = {}
        for package in ("sentence-transformers", "transformers", "torch", "numpy", "polars"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = "not-installed"
        return json.dumps(
            {
                "version": self.CACHE_VERSION,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "model": self._model_name,
                "revision": self._revision,
                "query_prefix": self._query_prefix,
                "title_prefix": self._title_prefix,
                "batch_size": self._batch_size,
                "device": self._device,
                "packages": packages,
            },
            sort_keys=True,
        ).encode()

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Compute features in resumable chunks; unpinned models bypass the cache."""
        texts = df.select(pl.col("query", "title").fill_null(""))
        if texts.is_empty():
            return df.with_columns(
                pl.Series(name, [], dtype=pl.Float64) for name in self.output_cols
            )
        dots = np.empty(df.height, dtype=np.float64)
        cos = np.empty(df.height, dtype=np.float64)
        identity = self._identity()
        total = (df.height + self._chunk_rows - 1) // self._chunk_rows
        print(f"{self._short_name()}: {df.height:,} пар, блоков: {total}", flush=True)
        if self._revision is None:
            print("Версия модели не закреплена: кэш отключён.", flush=True)
        for index, start in enumerate(range(0, df.height, self._chunk_rows), start=1):
            batch = texts.slice(start, self._chunk_rows)
            fingerprint = hashlib.sha256(identity)
            fingerprint.update(batch.hash_rows().to_numpy().tobytes())
            cache_path = self._cache_dir / f"{self._short_name()}_{fingerprint.hexdigest()}.parquet"
            if self._revision is not None and cache_path.exists():
                values = pl.read_parquet(cache_path)
                if values.columns != self.output_cols or values.height != batch.height:
                    raise ValueError(f"Invalid embedding cache chunk: {cache_path}")
            else:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    kwargs: dict[str, Any] = {"device": self._device, "local_files_only": True}
                    if self._revision is not None:
                        kwargs["revision"] = self._revision
                    try:
                        self._model = SentenceTransformer(self._model_name, **kwargs)
                    except OSError:
                        print(
                            f"{self._short_name()}: модели нет в локальном кэше, загрузка",
                            flush=True,
                        )
                        kwargs["local_files_only"] = False
                        self._model = SentenceTransformer(self._model_name, **kwargs)
                queries = [self._query_prefix + text for text in batch["query"].to_list()]
                titles = [self._title_prefix + text for text in batch["title"].to_list()]
                q_vec = self._encode(queries)
                t_vec = self._encode(titles)
                dot = np.einsum("ij,ij->i", q_vec, t_vec)
                norms = np.linalg.norm(q_vec, axis=1) * np.linalg.norm(t_vec, axis=1)
                values = pl.DataFrame({self._col_cos: dot / (norms + 1e-9), self._col_dot: dot})
                if self._revision is not None:
                    self._cache_dir.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=self._cache_dir) as temp_dir:
                        temp_path = Path(temp_dir) / cache_path.name
                        values.write_parquet(temp_path)
                        temp_path.replace(cache_path)
            rows = slice(start, start + batch.height)
            if not all(np.isfinite(values[col].to_numpy()).all() for col in self.output_cols):
                raise ValueError(f"Non-finite embedding features in chunk {index}")
            cos[rows] = values[self._col_cos].to_numpy()
            dots[rows] = values[self._col_dot].to_numpy()
            if index == 1 or index == total or index % 20 == 0:
                print(
                    f"{self._short_name()}: {min(start + batch.height, df.height):,}/{df.height:,}",
                    flush=True,
                )
        return df.with_columns(pl.Series(self._col_cos, cos), pl.Series(self._col_dot, dots))

    def _encode(self, texts: list[str]) -> NDArray[np.float32]:
        indices = {text: i for i, text in enumerate(dict.fromkeys(texts))}
        embeddings: NDArray[np.float32] = self._model.encode(
            list(indices),
            batch_size=self._batch_size,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return embeddings[[indices[text] for text in texts]]

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Compute features without fitting the pretrained encoder."""
        return self.transform(df)

    def _short_name(self) -> str:
        return self._model_name.split("/")[-1].replace("-", "_")
