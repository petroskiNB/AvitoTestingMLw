"""Оценка pctr в отложенный день с метрикой NDCG@10"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TOP_K = 10
DISCOUNTS = 1 / np.log2(np.arange(2, TOP_K + 2))


def dcg_at_10(ranked):
    positions = ranked.groupby("search_id", sort=False).cumcount()
    in_top = positions < TOP_K
    top = ranked.loc[in_top]
    contributions = top["target"] * DISCOUNTS[positions.loc[in_top].to_numpy()]
    return contributions.groupby(top["search_id"], sort=False).sum()


def ndcg_at_10(validation, score_column):
    ranked = validation.sort_values(["search_id", score_column, "item_id"], ascending=[True, False, True])
    ideal = validation.sort_values(["search_id", "target"], ascending=[True, False])
    ideal_dcg = dcg_at_10(ideal)
    eligible = ideal_dcg[ideal_dcg > 0]
    if eligible.empty:
        raise ValueError("The validation day has no searches with a positive target.")
    actual_dcg = dcg_at_10(ranked)
    return (actual_dcg.loc[eligible.index] / eligible).mean(), len(eligible)


def split_by_day(data, validation_day):
    train = data.loc[data["day"] < validation_day]
    validation = data.loc[data["day"] == validation_day]
    if train.empty or validation.empty:
        raise ValueError("Expected rows for the validation day and at least one earlier day.")
    train_searches = pd.Index(train["search_id"].unique())
    validation_searches = pd.Index(validation["search_id"].unique())
    if not train_searches.intersection(validation_searches).empty:
        raise ValueError("Some search_id values occur in both training and validation.")
    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path(__file__).with_name("train.csv.gz"))
    parser.add_argument("--validation-day", type=int, default=4)
    args = parser.parse_args()

    data = pd.read_csv(
        args.train,
        usecols=["search_id", "item_id", "day", "pctr", "target"],
        dtype={"search_id": "string", "item_id": "string", "pctr": "float64"},
    )
    train, validation = split_by_day(data, args.validation_day)
    if not np.isfinite(validation["pctr"].to_numpy()).all():
        raise ValueError("Expected a finite pctr for every validation row.")

    ndcg, eligible_searches = ndcg_at_10(validation, "pctr")
    print(f"Train: days {sorted(train['day'].unique().tolist())}, "
          f"{len(train):,} rows, {train['search_id'].nunique():,} searches")
    print(f"Validation: day {args.validation_day}, {len(validation):,} rows, "
          f"{validation['search_id'].nunique():,} searches, {eligible_searches:,} with a positive target")
    print("Search IDs shared by train and validation: 0")
    print(f"pctr NDCG@10: {ndcg:.8f}")


if __name__ == "__main__":
    main()
