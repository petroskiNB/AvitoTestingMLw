"""Тестируем на тестовой выборке"""

import argparse
from pathlib import Path
import pandas as pd
from catboost import CatBoostRanker
from pack_submission import CANDIDATE_KEY, align_predictions
from train_ranker import read_ranker_data

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--sample", type=Path, default=Path("sample_submission.csv"))
    parser.add_argument("--model", type=Path, default=Path("catboost_ranker.cbm"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()

    model = CatBoostRanker().load_model(str(args.model))
    test = read_ranker_data(args.test)
    predictions = test[CANDIDATE_KEY].copy()
    predictions["score"] = model.predict(test[model.feature_names_])

    sample_keys = pd.read_csv(
        args.sample,
        usecols=CANDIDATE_KEY,
        dtype="string",
        keep_default_na=False,
    )
    submission = align_predictions(sample_keys, predictions)
    submission.to_csv(args.output, index=False, mode="x", encoding="utf-8")
    print(f"Saved {len(submission):,} scores to {args.output}")


if __name__ == "__main__":
    main()
