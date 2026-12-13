"""Упаковать полный CSV прогнозов в компактный текст для Stepik."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from avito_ranker.pipeline.submission_packer import pack_submission as encode_top10

CANDIDATE_KEY = ["search_id", "item_id"]


def pack_submission(candidates):
    return encode_top10(pl.from_pandas(candidates))


def align_predictions(test_keys, predictions):
    if (
        list(predictions.columns).count("score") != 1
        or set(predictions.columns) != {*CANDIDATE_KEY, "score"}
        or len(predictions.columns) != 3
    ):
        raise ValueError("Ожидаются ровно три колонки: search_id,item_id,score")
    for frame in (test_keys, predictions):
        if (
            frame.empty
            or frame[CANDIDATE_KEY].isna().any().any()
            or frame[CANDIDATE_KEY].eq("").any().any()
        ):
            raise ValueError("Ожидаются непустые идентификаторы")
        if frame.duplicated(CANDIDATE_KEY).any():
            raise ValueError("Пара search_id,item_id повторяется")
    numeric = pd.to_numeric(predictions["score"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if not np.isfinite(numeric).all():
        raise ValueError("Каждый score должен быть конечным числом")
    if len(predictions) != len(test_keys):
        raise ValueError("Число пар в ответе отличается от test")
    merged = test_keys[CANDIDATE_KEY].merge(
        predictions.assign(score=numeric),
        on=CANDIDATE_KEY,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if merged.score.isna().any():
        raise ValueError("Наборы пар в test и ответе различаются")
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    types = {name: "string" for name in CANDIDATE_KEY}
    try:
        keys = pd.read_csv(
            args.candidates, usecols=CANDIDATE_KEY, dtype=types, keep_default_na=False
        )
        scores = pd.read_csv(
            args.submission, dtype=types, keep_default_na=False, float_precision="round_trip"
        )
        compact = pack_submission(align_predictions(keys, scores))
        with args.output.open("x", encoding="ascii") as output:
            output.write(compact)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Ошибка упаковки: {error}\n")
    print(f"{args.output} — {len(compact):,} байт")


if __name__ == "__main__":
    main()
