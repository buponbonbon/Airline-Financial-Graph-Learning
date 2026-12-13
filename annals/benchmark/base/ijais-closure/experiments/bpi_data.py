"""Read BPI 2019 events and construct amount/date candidate links."""
from collections import defaultdict
import hashlib

import numpy as np
import pandas as pd


CREATED = "Vendor creates invoice"
RECEIVED = "Record Invoice Receipt"
WINDOW_DAYS = 90
CSV_COLUMNS = {
    "case Company": "company",
    "case Vendor": "vendor",
    "case concept:name": "item",
    "event concept:name": "type",
    "event Cumulative net worth (EUR)": "amount",
    "event time:timestamp": "time",
}


def load(source):
    chunks = []
    for chunk in pd.read_csv(
        source,
        compression="infer",
        usecols=list(CSV_COLUMNS),
        encoding="cp1252",
        encoding_errors="replace",
        dtype=str,
        chunksize=150_000,
    ):
        chunk = chunk.rename(columns=CSV_COLUMNS)
        chunks.append(chunk[chunk.type.isin([CREATED, RECEIVED])])
    events = pd.concat(chunks, ignore_index=True).dropna(subset=["vendor"]).copy()
    stamp = pd.to_datetime(events.time, format="%d-%m-%Y %H:%M:%S.%f")
    events["day"] = stamp.to_numpy(dtype="datetime64[D]").astype(int)
    events["stamp"] = stamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    events["cents"] = np.rint(pd.to_numeric(events.amount, errors="raise") * 100).astype(np.int64)
    vendors = events.vendor.unique()
    held_out = {
        vendor for vendor in vendors
        if int(hashlib.sha256(vendor.encode()).hexdigest()[:8], 16) % 4 == 0
    }
    test = events.vendor.isin(held_out)
    return events.loc[~test], events.loc[test]


def reference_dates(events):
    """Use purchase order items with exactly one event of each invoice type."""
    labeled = events.dropna(subset=["item"])
    creates = labeled[labeled.type.eq(CREATED)]
    receipts = labeled[labeled.type.eq(RECEIVED)]
    unique_creates = creates[~creates.item.duplicated(keep=False)]
    unique_receipts = receipts[~receipts.item.duplicated(keep=False)]
    return unique_creates[unique_creates.item.isin(unique_receipts.item)].set_index("item").stamp


def candidate_indices(creates, receipts, *, asof=False):
    """Find same signed amount within the time window of each receipt."""
    by_amount = defaultdict(list)
    for index, cents in enumerate(creates.cents):
        by_amount[cents].append(index)
    receipt_indices, creation_indices = [], []
    creation_days = creates.day.to_numpy()
    creation_stamps = creates.stamp.to_numpy()
    receipt_stamps = receipts.stamp.to_numpy()
    for index, (cents, day) in enumerate(zip(receipts.cents, receipts.day)):
        candidates = np.asarray(by_amount.get(cents, []), dtype=int)
        matches = candidates[np.abs(day - creation_days[candidates]) <= WINDOW_DAYS]
        if asof:
            matches = matches[creation_stamps[matches] <= receipt_stamps[index]]
        receipt_indices.extend([index] * len(matches))
        creation_indices.extend(matches)
    return np.asarray(receipt_indices, dtype=int), np.asarray(creation_indices, dtype=int)
