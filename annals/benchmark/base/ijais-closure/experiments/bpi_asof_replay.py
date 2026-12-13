"""Compare fixed-prediction review queues using receipt-time BPI evidence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from . import bpi_close_inputs as month_model
from . import bpi_pair_baseline as pair_model
from .bpi_data import load, RECEIVED, reference_dates
from .bpi_close_replay import automation_roster
from .bpi_listwise import NeuralScorer, panel


TIME_SPLIT = pd.Timestamp("2018-07-01").value
COVERAGES = (0.3, 0.5, 0.7)


def pair_assignments(train, test, ids):
    features = [column for column in pair_model.FEATURES if column != "competitor"]
    model = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=1, early_stopping=False, random_state=716,
    )
    model.fit(train[features], train.correct_pair)
    scored = test.assign(score=model.predict_proba(test[features])[:, 1])
    months = scored.groupby(["id", "month"], as_index=False).agg(
        score=("score", "sum"), strongest_pair=("score", "max"),
    )
    months["score"] /= months.groupby("id").score.transform("sum")
    months = months.sort_values("score", ascending=False, kind="stable")
    top = months.drop_duplicates("id").set_index("id").loc[ids]
    second = months[months.groupby("id").cumcount().eq(1)].set_index("id")
    margin = top.score - second.score.reindex(ids, fill_value=0)
    return top.month.to_numpy(), top.score.to_numpy(), margin.to_numpy(), top.strongest_pair.to_numpy()


def neural_scores(train, test, predictions):
    scaler = StandardScaler().fit(train[month_model.FEATURES])
    x, mask, labels, _ = panel(train, scaler)
    z, zmask, _, months = panel(test, scaler)
    model = NeuralScorer(x.shape[-1])
    model.fit(x, mask, labels, "binary", 12).fit(x, mask, labels, "list", 10)
    logits, _ = model.score(z, zmask)
    scores = softmax(logits, axis=1)
    match = months == predictions[:, None]
    assert np.all(match.sum(axis=1) == 1)
    return scores[:, :-1].max(axis=1), (scores * match).sum(axis=1)


def run_replay(split, train_events, test_events, train_options, test_options, train_pairs, test_pairs):
    train_receipts = train_events[train_events.type.eq(RECEIVED)]
    test_receipts = test_events[test_events.type.eq(RECEIVED)]
    if split == "time_vendor":
        label_stamp = reference_dates(train_events).reindex(train_receipts.item).to_numpy()
        train_ids = train_receipts.index[(train_receipts.stamp < TIME_SPLIT) & (label_stamp < TIME_SPLIT)]
        test_ids = test_receipts.index[test_receipts.stamp >= TIME_SPLIT]
        train_options = train_options[train_options.id.isin(train_ids)]
        test_options = test_options[test_options.id.isin(test_ids)]
        train_pairs = train_pairs[train_pairs.id.isin(train_ids)]
        test_pairs = test_pairs[test_pairs.id.isin(test_ids)]

    info = test_options.sort_values(["id", "month"]).drop_duplicates("id").set_index("id")
    assert train_options.id.nunique() == train_pairs.id.nunique() and len(info) == test_pairs.id.nunique()
    assert set(train_options.id.unique()).isdisjoint(info.index)
    n_train, n_test = train_options.id.nunique(), len(info)
    missing = n_test - test_options.loc[test_options.correct, "id"].nunique()
    receipt_month = test_receipts.stamp.loc[info.index].to_numpy(dtype="datetime64[ns]").astype("datetime64[M]")
    batches = [np.flatnonzero(stamp == receipt_month) for stamp in np.unique(receipt_month)]
    print(split, n_train, n_test, "months", len(batches), "reference month absent", missing, flush=True)

    prediction, confidence, margin, pair_support = pair_assignments(train_pairs, test_pairs, info.index)
    neural_top, neural_proposal = neural_scores(train_options, test_options, prediction)
    cents = info.signed_cents.to_numpy()
    values = np.abs(cents)
    gold = info.reference_month.to_numpy()
    companies, company_names = pd.factorize(info.company, sort=True)
    value_per_company = np.bincount(companies, weights=values)
    total = values.sum()
    ranks = {
        "confidence": confidence,
        "margin": margin,
        "amount": -values,
        "amount_uncertainty": -values * (1 - confidence),
        "neural_top": neural_top,
        "neural_proposal": neural_proposal,
    }
    for label, tiebreak in (("confidence_tie_amount", -values), ("confidence_tie_support", pair_support)):
        order = np.lexsort((np.arange(len(info)), -tiebreak, -confidence))
        ranks[label] = np.empty(len(order), dtype=int)
        ranks[label][order] = -np.arange(len(order))
    ranks["pair_support"] = pair_support
    output, company_output = [], []
    evidence = test_options.set_index(["id", "month"]).loc[list(zip(info.index, prediction))]
    ranks["evidence_lag"] = -(evidence.min_lag.to_numpy())
    strata = [np.array_split(np.argsort(values[batch], kind="stable"), 10) for batch in batches]
    for coverage in COVERAGES:
        quotas = [round(coverage * len(batch)) for batch in batches]
        for rule, blocks in (("monthly", [None] * len(batches)), ("monthly_amount_deciles", strata)):
            for policy, score in ranks.items():
                selected = np.concatenate([
                    batch[automation_roster(score[batch], count, groups)]
                    for batch, count, groups in zip(batches, quotas, blocks)
                ])
                assert len(selected) == sum(quotas) == len(np.unique(selected))
                wrong = selected[prediction[selected] != gold[selected]]
                net = pd.DataFrame({
                    "company": np.tile(companies[wrong], 2), "month": np.r_[prediction[wrong], gold[wrong]],
                    "cents": np.r_[cents[wrong], -cents[wrong]],
                }).groupby(["company", "month"]).cents.sum()
                assert net.sum() == 0 and net.abs().sum() <= 2 * values[wrong].sum()
                period_error = net.abs().groupby("company").sum().reindex(range(len(company_names)), fill_value=0)
                output.append({
                    "split": split, "coverage": coverage, "rule": rule, "policy": policy, "train": n_train, "test": n_test,
                    "receipt_months": len(batches), "reference_month_absent": missing,
                    "automatic": len(selected), "review": n_test - len(selected), "wrong": len(wrong),
                    "value_share_pct": 100 * values[selected].sum() / total,
                    "gross_pct": 100 * values[wrong].sum() / total,
                    "company_month_l1_pct": 100 * period_error.sum() / total,
                })
                company_output.extend({"split": split, "coverage": coverage, "rule": rule, "policy": policy,
                                       "company_index": int(index), "error": value, "total_value": size}
                                      for index, (value, size) in enumerate(zip(period_error, value_per_company)))
    one_month = info.months.eq(1)
    cohort = {
        "split": split, "companies": len(company_names), "single_month": int(one_month.sum()),
        "single_month_wrong": int((one_month & info.month.ne(info.reference_month)).sum()),
    }
    return output, company_output, cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    train_events, test_events = load(args.data)
    print("Building receipt-time features", flush=True)
    train_options, test_options = [month_model.build(events, asof=True) for events in (train_events, test_events)]
    train_pairs, test_pairs = [pair_model.build(events, asof=True) for events in (train_events, test_events)]
    results, company_results, cohorts = [], [], []
    for split in ("vendor", "time_vendor"):
        rows, companies, cohort = run_replay(split, train_events, test_events, train_options, test_options, train_pairs, test_pairs)
        results.extend(rows)
        company_results.extend(companies)
        cohorts.append(cohort)
        print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out / "bpi_asof_replay.csv", index=False)
    pd.DataFrame(cohorts).to_csv(args.out / "cohort_diagnostics.csv", index=False)
    pd.DataFrame(company_results).to_csv(args.out / "company_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
