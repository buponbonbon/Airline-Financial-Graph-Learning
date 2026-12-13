"""Boost candidate pair scores and sum them per candidate month."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .bpi_data import CREATED, RECEIVED, WINDOW_DAYS, candidate_indices, reference_dates


FEATURES = [
    "lag", "signed", "month_gap", "log_edge_count", "month_support", "competitor",
    "log_amt", "day_of_receipt", "nearest", "fallback",
]


def build(events, *, asof=False):
    refs = reference_dates(events)
    batches = []
    for _, group in events.groupby(["company", "vendor"]):
        receipts = group[group.type.eq(RECEIVED)]
        creates = group[group.type.eq(CREATED)]
        if receipts.empty:
            continue
        receipt_rows, creation_rows = candidate_indices(creates, receipts, asof=asof)
        receipt_stamp = receipts.stamp.to_numpy(dtype="datetime64[ns]")
        create_stamp = creates.stamp.to_numpy(dtype="datetime64[ns]")
        receipt_month = receipt_stamp.astype("datetime64[M]").astype(int)
        create_month = create_stamp.astype("datetime64[M]").astype(int)
        delta = receipts.day.to_numpy()[receipt_rows] - creates.day.to_numpy()[creation_rows]
        degree = np.bincount(receipt_rows, minlength=len(receipts))
        competitors = np.bincount(creation_rows, minlength=len(creates))

        valid = refs.reindex(receipts.item).notna().to_numpy()
        correct = receipts.item.to_numpy()[receipt_rows] == creates.item.to_numpy()[creation_rows]
        has_correct_pair = np.bincount(receipt_rows[correct], minlength=len(receipts)) > 0
        nearest = np.full(len(receipts), WINDOW_DAYS + 1)
        np.minimum.at(nearest, receipt_rows, np.abs(delta))

        rows = np.r_[receipt_rows, np.arange(len(receipts))]
        month = np.r_[create_month[creation_rows], receipt_month]
        day_of_receipt = (receipt_stamp.astype("datetime64[D]") - receipt_stamp.astype("datetime64[M]")).astype(int)
        features = pd.DataFrame({
            "row": rows, "month": month,
            "lag": np.r_[np.abs(delta), np.full(len(receipts), WINDOW_DAYS + 1)],
            "signed": np.r_[delta, np.zeros(len(receipts))],
            "month_gap": month - receipt_month[rows],
            "log_edge_count": np.log1p(degree[rows]),
            "competitor": np.r_[np.log1p(competitors[creation_rows]), np.zeros(len(receipts))],
            "log_amt": np.log1p(np.abs(receipts.cents.to_numpy()[rows])),
            "day_of_receipt": day_of_receipt[rows],
            "nearest": np.r_[np.abs(delta) == nearest[receipt_rows], nearest == WINDOW_DAYS + 1],
            "fallback": np.arange(len(rows)) >= len(receipt_rows),
            "correct_pair": np.r_[correct, ~has_correct_pair],
            "id": receipts.index.to_numpy()[rows],
        })
        features["month_support"] = np.log1p(features.groupby(["row", "month"]).lag.transform("size"))
        batches.append(features.loc[valid[rows]])
    return pd.concat(batches, ignore_index=True)


def predict(train_events, test_events):
    train = build(train_events)
    test = build(test_events)
    model = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=1, early_stopping=False, random_state=716,
    )
    model.fit(train[FEATURES], train.correct_pair)
    test["score"] = model.predict_proba(test[FEATURES])[:, 1]
    months = test.groupby(["id", "month"], as_index=False).score.sum()
    months["score"] /= months.groupby("id").score.transform("sum")
    return months.sort_values("score", ascending=False, kind="stable").drop_duplicates("id").set_index("id")
