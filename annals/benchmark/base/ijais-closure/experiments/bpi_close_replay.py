"""Evaluate invoice-month predictions at fixed review budgets on BPI 2019."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import bpi_close_inputs, bpi_listwise, bpi_pair_baseline
from .bpi_data import load
from .export_web import export_web


def automation_roster(scores, count, amount_blocks=None):
    ranks = np.nan_to_num(scores, nan=-np.inf)
    if amount_blocks is None:
        return np.argsort(-ranks, kind="stable")[:count]
    ends = np.cumsum([len(block) for block in amount_blocks])
    quotas = np.diff(np.r_[0, np.rint(count * ends / len(ranks)).astype(int)])
    return np.concatenate([
        block[np.argsort(-ranks[block], kind="stable")][:quota]
        for block, quota in zip(amount_blocks, quotas)
    ])


def evaluate(info, predictions):
    cents = info.signed_cents.to_numpy(dtype=np.int64)
    gold = info.reference_month.to_numpy(dtype=int)
    company = info.company.to_numpy()
    value = np.abs(cents)
    total = value.sum()
    blocks = np.array_split(np.argsort(value, kind="stable"), 100)
    shared_rosters = {
        "same_pair": predictions["pair_sum"][1],
        "same_finetune": predictions["finetuned"][1],
    }
    results = []
    for method, (months, scores) in predictions.items():
        for coverage in (0.3, 0.5, 0.7):
            count = round(len(info) * coverage)
            rosters = {
                "individual": automation_roster(scores, count),
                "balanced": automation_roster(scores, count, blocks),
            }
            if method in ("pair_sum", "finetuned"):
                rosters.update({
                    rule: automation_roster(rank, count) for rule, rank in shared_rosters.items()
                })
            for rule, selected in rosters.items():
                assert len(selected) == len(np.unique(selected)) == count
                if not np.isfinite(scores[selected]).all():
                    continue
                wrong = selected[months[selected] != gold[selected]]
                # Perfect review would remove the error on reviewed cases.
                # Errors on automated cases move signed amounts between months.
                flows = pd.DataFrame({
                    "company": np.tile(company[wrong], 2),
                    "month": np.r_[months[wrong], gold[wrong]],
                    "amount": np.r_[cents[wrong], -cents[wrong]],
                })
                net = flows.groupby(["company", "month"]).amount.sum()
                gross = value[wrong].sum()
                error = net.abs().sum()
                assert net.sum() == 0 and error <= 2 * gross
                results.append({
                    "method": method, "rule": rule, "coverage": coverage,
                    "k": count, "review": len(info) - count, "wrong": len(wrong),
                    "value_coverage": value[selected].sum() / total,
                    "gross_wrong_ppm": 1e6 * gross / total,
                    "period_error_ppm": 1e6 * error / total,
                })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Official BPI 2019 CSV file or ZIP")
    parser.add_argument("--out", type=Path, default=Path("artifacts/bpi_close_replay.csv"))
    parser.add_argument("--export-web", type=Path, help="Write a local BPI-backed demo to this directory")
    args = parser.parse_args()

    print("Reading BPI 2019 events", flush=True)
    train_events, test_events = load(args.data)
    train = bpi_close_inputs.build(train_events)
    test = bpi_close_inputs.build(test_events)
    info = test.sort_values(["id", "month"]).drop_duplicates("id").set_index("id")
    print(f"Proxy-labeled receipts: {train.id.nunique():,} training, {len(info):,} held out", flush=True)

    neural_month, neural_score = bpi_listwise.predict(train, test)
    pair = bpi_pair_baseline.predict(train_events, test_events).loc[info.index]
    pair_month, pair_score = pair.month.to_numpy(), pair.score.to_numpy()
    stable = test[test.stable].set_index("id").reindex(info.index)
    value = np.abs(info.signed_cents.to_numpy())
    predictions = {
        "pair_sum": (pair_month, pair_score),
        "finetuned": (neural_month, neural_score),
        "stable": (stable.month.fillna(0).to_numpy(dtype=int), 1 / (1 + stable.min_lag.to_numpy())),
        "finetuned_value_priority": (neural_month, -(1 - neural_score) * value),
        "pair_sum_value_priority": (pair_month, -(1 - pair_score) * value),
    }
    results = evaluate(info, predictions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(results.round(3).to_string(index=False))
    if args.export_web is not None:
        export_web(args.export_web, info, test, pair_month, pair_score, neural_score)


if __name__ == "__main__":
    main()
