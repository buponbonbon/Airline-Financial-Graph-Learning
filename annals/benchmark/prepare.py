"""Construct direct risk inputs using the established replay boundaries."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from experiments.bpi_data import RECEIVED, load, reference_dates
from experiments.bpi_close_inputs import FEATURES
from experiments.bpi_listwise import NeuralScorer, panel as tensor_panel
from evaluate_support import (
    apply_neural, fixed_scores, generate_candidates, proposal_by_boosting, split,
)


def tables(panel, ids, proposal, stamp, confidence, cents):
    """Expose candidate and proposal summaries available when the invoice arrives."""
    groups = panel.groupby("id", sort=True)
    moments = groups.agg(
        nearest=("min_lag", "min"), farthest=("min_lag", "max"),
        options=("month", "size"), amount=("amount", "first"),
        evidence=("log_count", "sum")
    )
    assert np.array_equal(moments.index, ids)
    candidate = panel.merge(pd.DataFrame({"id": ids, "month": proposal}),
                            on=["id", "month"], validate="1:1").set_index("id").loc[ids]
    intake = np.asarray(stamp, dtype="datetime64[M]")
    days = np.asarray(stamp, dtype="datetime64[D]")
    return moments.assign(
        intake_day=(days - intake).astype(int) + 1,
        calendar_month=intake.astype(int) % 12 + 1,
        proposal_gap=proposal - intake.astype(int),
        proposal_lag=candidate.min_lag,
        proposal_count=candidate.log_count,
        confidence=confidence,
        sign=np.sign(cents),
    ).to_numpy(dtype=float)


def labels(options, ids, proposal, truth):
    supported = options.groupby("id", sort=True).correct.any().loc[ids].to_numpy()
    assert np.all(supported[truth == proposal])
    return np.where(truth == proposal, 0, np.where(supported, 1, 2))


def matched_neural(fit_options, test_options, proposal):
    scale = StandardScaler().fit(fit_options[FEATURES])
    x, mask, target, _ = tensor_panel(fit_options,scale)
    z, allowed, _, months = tensor_panel(test_options.assign(correct=False),scale)
    chosen = months == proposal[:,None]
    assert (chosen.sum(axis=1)==1).all()
    scores = {}
    for seed in range(716,721):
        model = NeuralScorer(x.shape[-1],seed)
        model.fit(x,mask,target,"binary",12).fit(x,mask,target,"list",10)
        post = softmax(model.score(z,allowed)[0],axis=1)
        scores[f"matched_listwise_{seed}"] = (chosen*post).sum(axis=1)
    return scores


def bpi(root, out):
    closure = root / "ijais-closure"
    cache = closure / "cache_bpi"
    anchor = closure / "results/bpi/seed716"
    tr, te = load(root / "afgl-frontier/external/bpi.zip")
    receipts = tr[tr.type.eq(RECEIVED)]
    gt = reference_dates(tr).reindex(receipts.item).to_numpy()
    start = pd.Timestamp("2018-04-01").value
    june = pd.Timestamp("2018-06-01").value
    july = pd.Timestamp("2018-07-01").value
    reserved = receipts.vendor.map(lambda v: int(hashlib.sha256(("dev:"+v).encode()).hexdigest()[:8],16)%4==0)
    dev = receipts[reserved & (receipts.stamp >= start) & (receipts.stamp < july)].sort_index()
    gt_stamps = pd.Series(gt, index=receipts.index).loc[dev.index].to_numpy()
    dev_truth = gt_stamps.astype("datetime64[ns]").astype("datetime64[M]").astype(int)
    devR = root / "ijais-joint/cache"
    with np.load(devR / "development_scores.npz") as f:
        dev_control = dict(f)
    with np.load(cache / "test_controls.npz") as f:
        control = dict(f)
    with np.load(devR / "test_scores.npz") as saved:
        assert np.array_equal(saved["prediction"], control["proposal"])
    dev_panel = pd.read_csv(cache / "train_panel.csv.gz", float_precision="round_trip")
    dev_panel = dev_panel[dev_panel.id.isin(dev.index)]
    keep = np.isfinite(gt_stamps)
    dev = dev[keep]
    gt_stamps = gt_stamps[keep]
    dev_truth = dev_truth[keep]
    assert len(dev) == 11420 and np.array_equal(dev_truth, np.load(devR / "development_truth.npy"))
    assert np.array_equal(dev.cents.to_numpy(),dev_control["cents"])
    assert np.array_equal(dev.stamp.to_numpy().astype("datetime64[ns]").astype("datetime64[M]").astype(int),
                          dev_control["receipt"])
    fit = (dev.stamp.to_numpy() < june) & (gt_stamps < june)
    cal = (dev.stamp.to_numpy() >= june) & (gt_stamps < july)
    learn = fit | cal
    keep_ids = dev.index[learn]
    assert keep_ids.isin(dev_panel.id).all()
    dev_panel = dev_panel[dev_panel.id.isin(keep_ids)]
    all_features = tables(dev_panel, keep_ids, dev_control["prediction"][learn],
                          dev.stamp.to_numpy()[learn].astype("datetime64[ns]"),
                          dev_control["confidence"][learn], dev.cents.to_numpy()[learn])
    all_labels = labels(dev_panel, keep_ids, dev_control["prediction"][learn], dev_truth[learn])
    X_dev, y_dev = all_features, all_labels
    fit, cal = fit[learn], cal[learn]
    panel = pd.read_csv(cache / "test_panel.csv.gz", float_precision="round_trip")
    ids = np.sort(panel.id.unique())
    test = te.loc[ids]
    assert np.array_equal(test.cents.to_numpy(), control["cents"])
    X_test = tables(panel, ids, control["proposal"], test.stamp.to_numpy().astype("datetime64[ns]"),
                    control["score"], control["cents"])
    matched = matched_neural(dev_panel[dev_panel.id.isin(keep_ids[fit])],panel,control["proposal"])
    np.savez_compressed(out / "bpi_matched.npz", **matched)
    np.savez_compressed(
        out / "bpi.npz", X_fit=X_dev[fit], y_fit=y_dev[fit], X_cal=X_dev[cal], y_cal=y_dev[cal],
        X_test=X_test, anchor=np.load(anchor / "anchor.npy"), **control
    )
    print("bpi fit and calibration", np.bincount(y_dev[fit]), np.bincount(y_dev[cal]), "test", len(test), flush=True)


def dinuba(root, out):
    path = root / "independent-ap/dinuba"
    dates = ["issue","received","paid","meeting"]
    data = pd.read_csv(path/"invoices.csv", index_col="id", parse_dates=dates)
    cutoff = pd.Timestamp("2026-01-01")
    pair_cutoff = pd.Timestamp("2025-09-01")
    calibrate = pd.Timestamp("2025-11-01")
    data["reference_month"] = data.issue.to_numpy(dtype="datetime64[M]").astype(int)
    data["intake_month"] = data.received.to_numpy(dtype="datetime64[M]").astype(int)
    options = generate_candidates(data, data, "paid")
    dev, later, train, test = split(data, options, cutoff)
    dev_proposal, proposal, confidence = proposal_by_boosting(train, test, dev, later, pair_cutoff)
    # Reuse the published anchor and neural scorer. The direct comparison
    # transforms the same case evidence for each of the new models.
    original, _ = fixed_scores(dev, later, train, test, (dev_proposal,proposal,confidence), dev.meeting >= pair_cutoff)
    allowed, scores = apply_neural(train, test)
    matches = allowed == proposal[:,None]
    neural = {f"full_{seed}": (matches*post).sum(axis=1) for seed, (post, _) in scores.items()}
    fit = ((dev.meeting >= pair_cutoff) & (dev.meeting < calibrate) & (dev.received < calibrate)).to_numpy()
    cal = (dev.meeting >= calibrate).to_numpy()
    # An intake-stage pair score is unavailable for the earlier dev cases
    # in the published transfer helper, so omit it in both splits here.
    X_dev = tables(train, dev.index, dev_proposal, dev.received, np.zeros(len(dev)), dev.cents.to_numpy())
    X_test = tables(test, later.index, proposal, later.received, np.zeros(len(later)), later.cents.to_numpy())
    y_dev = labels(train, dev.index, dev_proposal, dev.reference_month.to_numpy())
    matched = matched_neural(train[train.id.isin(dev.index[fit])],test,proposal)
    np.savez_compressed(out / "dinuba_matched.npz", **matched)
    np.savez_compressed(
        out / "dinuba.npz", X_fit=X_dev[fit], y_fit=y_dev[fit], X_cal=X_dev[cal], y_cal=y_dev[cal],
        X_test=X_test, anchor=original["direct_boosted"], score=confidence, proposal=proposal,
        cents=later.cents.to_numpy(), company=np.zeros(len(later),int), invoice=later.intake_month.to_numpy(),
        direct_boosted_times_amount=original["direct_boosted_times_amount"], **neural
    )
    np.save(out / "dinuba_reference.npy", later.reference_month.to_numpy())
    print("dinuba fit and calibration", np.bincount(y_dev[fit]), np.bincount(y_dev[cal]), "test", len(later), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bpi(args.work, args.out)
    dinuba(args.work, args.out)
