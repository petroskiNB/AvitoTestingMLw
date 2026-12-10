"""Обучение CatBoost и сравните его результатов с результатами pctr в день ожидания"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from baseline import ndcg_at_10, split_by_day
from pack_submission import CANDIDATE_KEY

CATEGORICAL_FEATURES = ["category", "location_id"]
FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    *CATEGORICAL_FEATURES,
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d"
]

def read_ranker_data(path, *, labeled=False):
    dtypes = dict.fromkeys(FEATURES, "float32")
    dtypes.update(dict.fromkeys([*CANDIDATE_KEY, *CATEGORICAL_FEATURES], "string"))
    dtypes["pctr"] = "float64"
    if labeled:
        dtypes.update(day="int16", target="int8")
    data = pd.read_csv(path, usecols=list(dtypes), dtype=dtypes)
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].fillna("__missing__").astype(object)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path(__file__).with_name("train.csv.gz"))
    parser.add_argument("--validation-day", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("catboost_ranker.cbm"))
    args = parser.parse_args()

    data = read_ranker_data(args.train, labeled=True)
    train, validation = split_by_day(data, args.validation_day)
    train = train.sort_values("search_id", kind="stable")
    train_pool = Pool(train[FEATURES], label=train["target"], group_id=train["search_id"], cat_features=CATEGORICAL_FEATURES,)

    baseline_score, eligible_searches = ndcg_at_10(validation, "pctr")
    print(f"Train: days {sorted(train['day'].unique().tolist())}, "
          f"{len(train):,} rows, {train['search_id'].nunique():,} searches", flush=True)
    print(f"Validation: day {args.validation_day}, {len(validation):,} rows, "
          f"{eligible_searches:,} searches included in NDCG@10", flush=True)
    print(f"pctr NDCG@10: {baseline_score:.8f}", flush=True)

    model = CatBoostRanker(
        loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=3",
        iterations=args.iterations,
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        thread_count=8,
        verbose=20,
        allow_writing_files=False
    )
    # День 4 только для финального сравнения
    model.fit(train_pool)

    evaluation = validation[["search_id", "item_id", "target"]].copy()
    evaluation["score"] = model.predict(validation[FEATURES])
    if not np.isfinite(evaluation["score"].to_numpy()).all():
        raise ValueError("CatBoost returned a non-finite score.")
    ranker_score, _ = ndcg_at_10(evaluation, "score")
    print(f"CatBoostRanker NDCG@10: {ranker_score:.8f}")
    print(f"Absolute change: {ranker_score - baseline_score:+.8f}")
    print(f"Relative change: {ranker_score / baseline_score - 1:+.2%}")
    model.save_model(str(args.output))
    print(f"Saved model: {args.output.resolve()}")


if __name__ == "__main__":
    main()
