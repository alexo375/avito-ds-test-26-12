import hashlib
import json

import polars as pl


def frame_fingerprint(frame: pl.DataFrame) -> str:
    """Fingerprint ordered rows, schema and the Polars version of a data frame."""
    metadata = {
        "schema": [(name, str(dtype)) for name, dtype in frame.schema.items()],
        "polars": pl.__version__,
    }
    digest = hashlib.sha256(json.dumps(metadata, ensure_ascii=False).encode())
    digest.update(frame.hash_rows().to_numpy().tobytes())
    return digest.hexdigest()
