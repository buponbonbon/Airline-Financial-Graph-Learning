"""Test the BPI outside option on a dated, independent municipal invoice archive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.bpi_close_inputs import FEATURES
from experiments.bpi_close_replay import automation_roster
from experiments.bpi_listwise import NeuralScorer, panel
from experiments.strong_additive import certified_additive


WINDOW = 90
SEEDS = range(716, 721)
CASE_COVERAGE = (0.3, 0.5, 0.7)
TRAIN_BEFORE = pd.Timestamp("2026-01-01")
PAIR_FIT_BEFORE = pd.Timestamp("2025-09-01")


def generate_candidates(invoices, history, availability):
    """Give a query only earlier, independently dated historical rows."""
    groups = history.groupby(["vendor", "cents"]).indices
    days = invoices.received.to_numpy(dtype="datetime64[D]").astype(int)
    issue_days = history.issue.to_numpy(dtype="datetime64[D]").astype(int)
    issue_months = history.issue.to_numpy(dtype="datetime64[M]").astype(int)
    labels = invoices.issue.to_numpy(dtype="datetime64[M]").astype(int)
    intake_months = invoices.received.to_numpy(dtype="datetime64[M]").astype(int)
    witnesses = history[availability].to_numpy(dtype="datetime64[D]").astype(int)
    amount = invoices.cents.to_numpy()
    result = []
    for key, cases in invoices.groupby(["vendor", "cents"]).indices.items():
        indices = groups.get(key, np.empty(0, dtype=int))
        for i in cases:
            age = days[i] - issue_days[indices]
            seen = indices[(witnesses[indices] < days[i]) & (age >= 0) & (age <= WINDOW)]
            assert witnesses[seen].max(initial=-1) < days[i]
            receipt_month = intake_months[i]
            option_months = np.union1d(issue_months[seen], receipt_month)
            nearest = (days[i] - issue_days[seen]).min(initial=WINDOW+1)
            for month in option_months:
                lags = days[i] - issue_days[seen[issue_months[seen] == month]]
                minimum = lags.min(initial=WINDOW+1)
                result.append({
                    "id": i, "month": month, "correct": month == labels[i],
                    "min_lag": minimum, "avg_lag": lags.mean() if len(lags) else WINDOW+1,
                    "log_count": np.log1p(len(lags)), "fraction_before": 1.0 if len(lags) else 0.5,
                    "month_gap": month-receipt_month, "is_receipt": month == receipt_month,
                    "months": len(option_months), "amount": np.log1p(amount[i]),
                    "nearest_month": minimum == nearest,
                })
    return pd.DataFrame.from_records(result).sort_values(["id", "month"]).reset_index(drop=True)


def proposal_by_boosting(train, test, dev, later, pair_cutoff):
    pairs = train.loc[train.id.isin(dev.index[dev.meeting < pair_cutoff])]
    earliest = pairs.copy()
    absent = ~earliest.groupby("id").correct.transform("any")
    earliest["target"] = earliest.correct | (absent & earliest.is_receipt)
    columns = [*FEATURES, "intake_day"]
    model = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=1.0, random_state=716, early_stopping=False,
    ).fit(earliest[columns], earliest.target)

    def predict(frame):
        pair_score = model.predict_proba(frame[columns])[:, 1]
        totals = pd.Series(pair_score).groupby(frame.id.reset_index(drop=True)).transform("sum")
        data = frame.assign(pair_score=pair_score / totals.to_numpy())
        top = data.loc[data.groupby("id").pair_score.idxmax()]
        return top.sort_values("id")

    train_prop, test_prop = predict(train), predict(test)
    assert np.array_equal(train_prop.id, dev.index) and np.array_equal(test_prop.id, later.index)
    return train_prop.month.to_numpy(), test_prop.month.to_numpy(), test_prop.pair_score.to_numpy()


def case_inputs(frame, cases, proposal):
    grouped = frame.groupby("id", sort=True)
    moments = grouped.agg(
        nearest=("min_lag", "min"), farthest=("min_lag", "max"),
        options=("month", "size"), amount=("amount", "first"), evidence=("log_count", "sum"),
    )
    moments["intake_day"] = cases.received.dt.day.to_numpy()
    moments["calendar_month"] = cases.received.dt.month.to_numpy()
    moments["proposal_gap"] = proposal - cases.intake_month.to_numpy()
    selected = frame.month.eq(frame.id.map(dict(zip(cases.index, proposal, strict=True))))
    moments["proposal_lag"] = frame.loc[selected, "min_lag"].to_numpy()
    return moments


def split(invoices, frame, cutoff):
    dev = invoices.loc[(invoices.received < cutoff) & (invoices.meeting < cutoff)]
    later = invoices.loc[invoices.received >= cutoff]
    train = frame.loc[frame.id.isin(dev.index)].copy()
    test = frame.loc[frame.id.isin(later.index)].copy()
    for group in (train, test):
        group["intake_day"] = group.id.map(invoices.received.dt.day)
    return dev, later, train, test


def apply_neural(train, test):
    scaler = StandardScaler().fit(train[FEATURES])
    x, mask, target, _ = panel(train, scaler)
    z, test_mask, _, months = panel(test, scaler)
    closed_mask = test_mask.copy()
    closed_mask[:, -1] = False
    logits_by_seed = {}
    for seed in SEEDS:
        model = NeuralScorer(x.shape[-1], seed)
        model.fit(x, mask, target, "binary", 12).fit(x, mask, target, "list", 10)
        logits, _ = model.score(z, test_mask)
        full = softmax(logits, axis=1)
        without = softmax(np.where(closed_mask, logits, -1e8), axis=1)
        assert np.allclose(full[:, :-1], without[:, :-1] * (1 - full[:, -1:]), atol=1e-6)
        logits_by_seed[seed] = (full, without)
    return months, logits_by_seed


def fixed_scores(dev, later, train, test, proposals, dates):
    train_prop, test_prop, boosted = proposals
    train_inputs = case_inputs(train, dev, train_prop)
    test_inputs = case_inputs(test, later, test_prop)
    support = train.groupby("id", sort=True).correct.any()
    valid_fit = dates.to_numpy()
    hits = train_prop == dev.reference_month.to_numpy()
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=400))
    logistic.fit(train_inputs.loc[valid_fit], hits[valid_fit])
    direct = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
        random_state=716, early_stopping=False,
    ).fit(train_inputs.loc[valid_fit], hits[valid_fit])
    support_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=400))
    support_model.fit(train_inputs.drop(columns=["proposal_gap", "proposal_lag"]), support)
    p_support = support_model.predict_proba(test_inputs.drop(columns=["proposal_gap", "proposal_lag"]))[:, 1]
    direct_score = direct.predict_proba(test_inputs)[:, 1]
    amount = later.cents.to_numpy() / 100.0
    scores = {
        "direct_logistic": logistic.predict_proba(test_inputs)[:, 1],
        "direct_boosted": direct_score,
        "direct_boosted_times_amount": -(1-direct_score) * amount,
        "smaller_amount": -amount,
        "receive_day": -later.received.dt.day.to_numpy(),
    }
    if boosted is not None:
        scores["pair_boosted_confidence"] = boosted
    return scores, p_support


def choose_rosters(cases, scores, anchor):
    intakes = cases.intake_month.to_numpy()
    amounts = cases.cents.to_numpy()
    records = []
    for month in np.unique(intakes):
        idx = np.random.default_rng(716 + int(month)).permutation(np.flatnonzero(intakes == month))
        values = amounts[idx] / amounts[idx].sum()
        groups = np.array_split(np.argsort(values, kind="stable"), min(len(idx), 10))
        for fraction in CASE_COVERAGE:
            count = round(fraction * len(idx))
            if not (0 < count < len(idx)):
                continue
            initial = np.zeros(len(idx), bool)
            initial[automation_roster(anchor[idx], count, groups)] = True
            target = values[initial].sum()
            low, high = max(0., target-.005), min(1., target+.005)
            for label, score in scores.items():
                local = np.asarray(score[idx], dtype=float)
                scaled = local.max() - local
                scaled /= max(np.ptp(local), 1e-12)
                if not np.ptp(local):
                    # Receipt-date-independent deterministic tie control.
                    local = np.random.default_rng(716 + int(month)).uniform(size=len(idx))
                    scaled = 1-local
                choices, gap = certified_additive(initial, groups, scaled, values, (low, high))
                assert int(choices.sum()) == count
                records.append((month, fraction, label, idx[choices], gap, target))
    return records


def measure(cases, proposal, supported, records):
    amounts = cases.cents.to_numpy()
    reference = cases.reference_month.to_numpy()
    months = cases.intake_month.to_numpy()
    rows = []
    transfers = []
    for month, fraction, label, automatic, gap, target in records:
        denominator = amounts[months == month].sum()
        wrong = automatic[proposal[automatic] != reference[automatic]]
        rows.append({
            "intake_month": month, "policy": label, "coverage": fraction, "n": int((months == month).sum()),
            "automatic": len(automatic), "denominator_cents": denominator,
            "automated_cents": amounts[automatic].sum(), "wrong": len(wrong),
            "wrong_cents": amounts[wrong].sum(), "outside_automatic": int((~supported[automatic]).sum()),
            "assignment_target_pct": 100 * target, "value_pct": 100 * amounts[automatic].sum()/denominator,
            "solver_gap": gap,
        })
        for i in wrong:
            transfers.extend([(month, label, fraction, proposal[i], int(amounts[i])),
                              (month, label, fraction, reference[i], -int(amounts[i]))])
    rows = pd.DataFrame(rows)
    transfers = pd.DataFrame(transfers, columns=["intake_month", "policy", "coverage", "outcome_month", "cents"])
    transfers = transfers.groupby(["intake_month", "policy", "coverage", "outcome_month"],
                                  as_index=False).cents.sum()
    return rows, transfers


def summary(monthly, transfers):
    keys = ["policy", "coverage"]
    pooled = monthly.groupby(keys).sum(numeric_only=True)
    movement = transfers.groupby([*keys, "outcome_month"]).cents.sum()
    net = movement.abs().groupby(level=keys).sum().reindex(pooled.index, fill_value=0)
    assert (net <= 2 * pooled.wrong_cents).all()
    pooled["net_pct"] = 100 * net / pooled.denominator_cents
    pooled["gross_pct"] = 100 * pooled.wrong_cents / pooled.denominator_cents
    pooled["value_pct"] = 100 * pooled.automated_cents / pooled.denominator_cents
    return pooled[["n", "automatic", "wrong", "outside_automatic", "gross_pct", "net_pct", "value_pct"]]


def evaluate(root, available, cutoff, pair_cutoff, history_path):
    dates = ["issue", "paid", "meeting"]
    data = pd.read_csv(root/"invoices.csv", index_col="id", parse_dates=[*dates, "received"])
    previous = pd.read_csv(history_path, parse_dates=dates) if history_path else data
    run = f"{available}_expanded" if history_path else available
    data["reference_month"] = data.issue.to_numpy(dtype="datetime64[M]").astype(int)
    data["intake_month"] = data.received.to_numpy(dtype="datetime64[M]").astype(int)
    options = generate_candidates(data, previous, available)
    dev, later, train, test = split(data, options, cutoff)
    option_count = test.groupby("id", sort=True).size()
    supported = test.groupby("id", sort=True).correct.any().to_numpy()
    assert len(supported) == len(later)
    print(run, "train", len(dev), "test", len(later),
          "outside", int((~supported).sum()), "multiple", int(option_count.gt(1).sum()), flush=True)
    by_month = pd.DataFrame({"month": later.received.dt.to_period("M"),
                             "outside": ~supported, "multiple": option_count.gt(1)})
    by_month.groupby("month").agg(n=("outside", "size"), outside=("outside", "sum"),
                                  multiple=("multiple", "sum")).to_csv(root/f"{run}_cohort.csv")
    months, neural = apply_neural(train, test)
    work = {
        "receipt": (dev.intake_month.to_numpy(), later.intake_month.to_numpy(), None),
        "boosted": proposal_by_boosting(train, test, dev, later, pair_cutoff),
    }
    for label, proposals in work.items():
        real = later.reference_month.to_numpy()
        chosen = proposals[1]
        matched = months == chosen[:, None]
        assert matched.sum(axis=1).min() == 1 and matched.sum(axis=1).max() == 1
        dates = dev.meeting >= pair_cutoff if label == "boosted" else dev.meeting.notna()
        scores, support = fixed_scores(dev, later, train, test, proposals, dates)
        for seed, (full, without) in neural.items():
            conditional = (matched * without).sum(axis=1)
            scores[f"full_{seed}"] = (matched * full).sum(axis=1)
            scores[f"closed_{seed}"] = conditional
            scores[f"factorized_{seed}"] = support * conditional
        grades = []
        for name, score in scores.items():
            grades.append({"policy": name, "error_ap": average_precision_score(real!=chosen, -score),
                           "error_auc": roc_auc_score(real!=chosen, -score)})
        pd.DataFrame(grades).to_csv(root/f"{run}_{label}_ranks.csv", index=False)
        rosters = choose_rosters(later, scores, scores["direct_boosted"])
        monthly, transfers = measure(later, chosen, supported, rosters)
        monthly.to_csv(root/f"{run}_{label}_monthly.csv", index=False)
        transfers.to_csv(root/f"{run}_{label}_transfers.csv", index=False)
        pooled = summary(monthly, transfers)
        pooled.to_csv(root/f"{run}_{label}_result.csv")
        if label == "receipt":
            extra = {"support_logistic_auc": roc_auc_score(supported, support),
                     "support_logistic_brier": brier_score_loss(supported, support)}
            print(extra, flush=True)
        print(label, pooled.xs(.5, level="coverage").round(5).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--availability", choices=["paid", "meeting"], required=True)
    parser.add_argument("--train-before", type=pd.Timestamp, default=TRAIN_BEFORE)
    parser.add_argument("--pair-fit-before", type=pd.Timestamp, default=PAIR_FIT_BEFORE)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.availability, args.train_before, args.pair_fit_before, args.history)
