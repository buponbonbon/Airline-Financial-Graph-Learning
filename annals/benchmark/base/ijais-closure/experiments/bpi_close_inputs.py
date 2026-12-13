"""Aggregate the candidate invoice events by month for each receipt."""
import numpy as np
import pandas as pd

from .bpi_data import CREATED, RECEIVED, WINDOW_DAYS, candidate_indices, reference_dates


FEATURES = [
    "min_lag", "avg_lag", "log_count", "fraction_before", "month_gap",
    "is_receipt", "months", "amount", "nearest_month",
]


def build(events, *, asof=False):
    refs = reference_dates(events)
    batches = []
    for (company, _), group in events.groupby(["company", "vendor"]):
        receipts = group[group.type.eq(RECEIVED)]
        creates = group[group.type.eq(CREATED)]
        if receipts.empty:
            continue
        receipt_rows, creation_rows = candidate_indices(creates, receipts, asof=asof)
        receipt_stamp = receipts.stamp.to_numpy(dtype="datetime64[ns]")
        creation_stamp = creates.stamp.to_numpy(dtype="datetime64[ns]")
        receipt_month = receipt_stamp.astype("datetime64[M]").astype(int)
        creation_month = creation_stamp.astype("datetime64[M]").astype(int)
        delta = receipts.day.to_numpy()[receipt_rows] - creates.day.to_numpy()[creation_rows]

        options = pd.DataFrame({
            "row": receipt_rows, "month": creation_month[creation_rows],
            "lag": np.abs(delta), "before": delta >= 0,
        }).groupby(["row", "month"], as_index=False).agg(
            min_lag=("lag", "min"), avg_lag=("lag", "mean"),
            count=("lag", "size"), fraction_before=("before", "mean"),
        )
        fallback = pd.DataFrame({"row": np.arange(len(receipts)), "month": receipt_month})
        options = options.merge(fallback, on=["row", "month"], how="outer")
        rows = options.row.to_numpy()
        has_candidate = options["count"].notna()
        options["stable"] = (
            has_candidate.groupby(options.row).transform("sum").eq(1) & has_candidate
        )
        options["is_receipt"] = options.month.to_numpy() == receipt_month[rows]
        options["month_gap"] = options.month.to_numpy() - receipt_month[rows]
        options["months"] = options.groupby("row").month.transform("size")
        options["log_count"] = np.log1p(options["count"].fillna(0))

        cents = receipts.cents.to_numpy()[rows]
        options["amount"] = np.log1p(np.abs(cents))
        options["min_lag"] = options.min_lag.fillna(WINDOW_DAYS + 1)
        options["avg_lag"] = options.avg_lag.fillna(WINDOW_DAYS + 1)
        options["fraction_before"] = options.fraction_before.fillna(0.5)
        options["nearest_month"] = options.min_lag.eq(options.groupby("row").min_lag.transform("min"))

        truth = refs.reindex(receipts.item).to_numpy()[rows]
        reference_month = pd.to_datetime(truth).to_numpy().astype("datetime64[M]").astype(int)
        options["correct"] = reference_month == options.month
        options["reference_month"] = reference_month
        options["signed_cents"] = cents
        options["company"] = company
        options["id"] = receipts.index.to_numpy()[rows]
        batches.append(options.loc[~np.isnan(truth)])
    return pd.concat(batches, ignore_index=True)
