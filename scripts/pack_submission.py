"""Упаковать полный CSV прогнозов в компактный текст для Stepik."""

import argparse
from pathlib import Path

import pandas as pd
import polars as pl

from avito_ranker.pipeline.submission.submission_packer import align_predictions, pack_submission

CANDIDATE_KEY = ["search_id", "item_id"]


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
        compact = pack_submission(align_predictions(pl.from_pandas(keys), pl.from_pandas(scores)))
        with args.output.open("x", encoding="ascii") as output:
            output.write(compact)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Ошибка упаковки: {error}\n")
    print(f"{args.output} — {len(compact):,} байт")


if __name__ == "__main__":
    main()
