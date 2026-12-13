"""Prepare receipt-time predictions, month distributions, and separate outcomes."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from . import bpi_close_inputs as month_model
from . import bpi_pair_baseline as pair_model
from .bpi_asof_replay import pair_assignments
from .bpi_data import RECEIVED, load, reference_dates
from .bpi_listwise import NeuralScorer, panel

OFFSETS = np.arange(-12, 13)
OFFSET_MIN = int(OFFSETS[0])
OFFSET_MAX = int(OFFSETS[-1])


def receipt_table(options):
    ordered = options.sort_values(["id", "month"])
    info = ordered.drop_duplicates("id").set_index("id")
    receipt = ordered[ordered.is_receipt].set_index("id").month.loc[info.index]
    return info, receipt


def offset_features(options, info, receipt, stamp):
    relative = options.month.to_numpy() - receipt.loc[options.id].to_numpy()
    features = []
    for lag in (-3, -2, -1, 0):
        subset = options.loc[relative == lag].set_index("id").reindex(info.index)
        features.extend([subset.log_count.fillna(0), subset.min_lag.fillna(91)])
    day_of_month = (stamp.astype("datetime64[D]") - stamp.astype("datetime64[M]")).astype(int)
    features.extend([info.amount, info.months, np.sign(info.signed_cents), day_of_month])
    return np.column_stack(features)


def split_indices(events, *, development):
    receipts = events[events.type.eq(RECEIVED)]
    cutoff = pd.Timestamp("2018-04-01" if development else "2018-07-01").value
    truth_stamps = reference_dates(events).reindex(receipts.item).to_numpy()
    early = (receipts.stamp < cutoff) & (truth_stamps < cutoff)
    if not development:
        return receipts.index[early], None
    dev_vendor = lambda name: int(hashlib.sha256(("dev:" + name).encode()).hexdigest()[:8], 16) % 4 == 0
    reserved = receipts.vendor.isin({v for v in receipts.vendor.unique() if dev_vendor(v)})
    late = (receipts.stamp >= cutoff) & (receipts.stamp < pd.Timestamp("2018-07-01").value)
    return receipts.index[early & ~reserved], receipts.index[late & reserved]


def prepare(name, train_events, held_events, train_opts, held_opts, train_pairs, held_pairs, out):
    development = name == "development"
    train_ids, eval_ids = split_indices(train_events, development=development)
    if development:
        eval_events, eval_opts, eval_pairs = train_events, train_opts, train_pairs
    else:
        eval_events, eval_opts, eval_pairs = held_events, held_opts, held_pairs
        eval_ids = held_events.index[
            held_events.type.eq(RECEIVED) & (held_events.stamp >= pd.Timestamp("2018-07-01").value)
        ]
    tr_opts = train_opts[train_opts.id.isin(train_ids)]
    te_opts = eval_opts[eval_opts.id.isin(eval_ids)]
    info, receipt = receipt_table(te_opts)
    train_info, train_receipt = receipt_table(tr_opts)
    stamp = eval_events.stamp.loc[info.index].to_numpy(dtype="datetime64[ns]")
    train_stamp = train_events.stamp.loc[train_info.index].to_numpy(dtype="datetime64[ns]")
    assert np.array_equal(receipt.to_numpy(), stamp.astype("datetime64[M]").astype(int))
    print(name, "train", len(train_info), "eval", len(info), flush=True)
    prediction, confidence, margin, _ = pair_assignments(
        train_pairs[train_pairs.id.isin(train_ids)], eval_pairs[eval_pairs.id.isin(eval_ids)], info.index
    )

    scaler = StandardScaler().fit(tr_opts[month_model.FEATURES])
    x, mask, target, _ = panel(tr_opts, scaler)
    y, ym, _, candidate_months = panel(te_opts, scaler)
    mdl = NeuralScorer(x.shape[-1]).fit(x, mask, target, "binary", 12).fit(x, mask, target, "list", 10)
    prob = softmax(mdl.score(y, ym)[0], axis=1)
    neural = prob[:, :-1].max(axis=1)
    neural_proposal = np.sum(prob * (candidate_months == prediction[:, None]), axis=1)
    del x, y, mdl

    offset_model = HistGradientBoostingClassifier(
        max_iter=65, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1,
        early_stopping=False, random_state=716,
    )
    target_offset = (train_info.reference_month - train_receipt).clip(OFFSET_MIN, OFFSET_MAX)
    offset_model.fit(offset_features(tr_opts, train_info, train_receipt, train_stamp), target_offset)
    offset_p = np.zeros((len(info), len(OFFSETS)))
    offset_p[:, offset_model.classes_ - OFFSET_MIN] = offset_model.predict_proba(
        offset_features(te_opts, info, receipt, stamp)
    )
    offered = np.zeros_like(offset_p)
    row, col = np.where(ym[:, :-1])
    ix = candidate_months[row, col] - receipt.to_numpy()[row] - OFFSET_MIN
    assert np.all((ix >= 0) & (ix < len(OFFSETS)))
    available = np.zeros_like(offered, dtype=bool)
    available[row, ix] = True
    offered[row, ix] = prob[row, col]
    outside = np.where(available, 0.0, offset_p + 1e-12)
    outside /= outside.sum(axis=1, keepdims=True)
    list_p = offered + prob[:, -1, None] * outside
    assert np.allclose(list_p.sum(axis=1), 1)
    np.savez_compressed(out / f"{name}_scores.npz", receipt=receipt.to_numpy(), prediction=prediction,
                        cents=info.signed_cents.to_numpy(), company=pd.factorize(info.company, sort=True)[0],
                        confidence=confidence, neural=neural, neural_proposal=neural_proposal, margin=margin,
                        list_p=list_p, offset_p=offset_p)
    # Keep realized outcomes in a separate file from algorithm inputs.
    np.save(out / f"{name}_truth.npy", info.reference_month.to_numpy())
    print(name, "cached", len(info), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tr, te = load(args.data)
    print("Building common receipt-time inputs", flush=True)
    t1, t2 = [month_model.build(e, asof=True) for e in (tr, te)]
    p1, p2 = [pair_model.build(e, asof=True) for e in (tr, te)]
    for name in ("development", "test"):
        prepare(name, tr, te, t1, t2, p1, p2, args.out)


if __name__ == "__main__":
    main()
