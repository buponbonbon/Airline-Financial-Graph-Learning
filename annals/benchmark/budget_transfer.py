"""Select a policy and case budget on earlier batches and evaluate later batches."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from dependence_bound import bounds
import economic_frontier as frontier


SITES = (
    "bpi_previous", "tyreso_previous", "tyreso_later", "ylojarvi_previous",
    "inkoo", "kirkkonummi", "akaa", "ita_uusimaa",
)
SUCCESS = (0.9, 1.0)


def evaluate_site(site_dir):
    with np.load(site_dir / "cases.npz") as f:
        data = dict(f)
    with np.load(site_dir / "selection.npz") as f:
        rosters = dict(f)
    candidate = (site_dir / "candidate.txt").read_text().strip()
    months = np.unique(data["invoice"])
    assert len(months) >= 2
    last_early = months[len(months) // 2 - 1]
    early = data["invoice"] <= last_early
    frames = []
    for window, keep in (("early", early), ("late", ~early)):
        records = {key: values[keep] for key, values in data.items()}
        local_index = np.full(len(keep), -1)
        local_index[keep] = np.arange(keep.sum())
        selected = {key: local_index[ids[keep[ids]]] for key, ids in rosters.items()}
        for choice, indices in selected.items():
            coverage = float(choice.split("__", 1)[0])
            month_counts = np.unique(records["invoice"], return_counts=True)[1]
            assert len(indices) == sum(round(n * coverage) for n in month_counts)
        points = frontier.economic_metrics(records, selected)
        points = bounds(records, selected, points)
        # At complete correction the expected discrepancy and its bound are exact.
        points = points.assign(net=points["dependence_upper_pct"])
        frames.append(points.assign(
            site=site_dir.name, window=window, candidate=candidate,
            first_month=str(np.datetime64("1970-01", "M") +
                            np.timedelta64(int(records["invoice"].min()), "M")),
            last_month=str(np.datetime64("1970-01", "M") +
                           np.timedelta64(int(records["invoice"].max()), "M")),
        ))
    columns = [
        "site", "window", "candidate", "first_month", "last_month",
        "p_review", "choice", "policy", "coverage", "n", "reviews",
        "net", "gross_pct", "auto_value_pct",
    ]
    return pd.concat(frames, ignore_index=True)[columns]


def within_limits(frame, limits):
    return (frame["net"].le(limits[0]) & frame["gross_pct"].le(limits[1])
            & frame["auto_value_pct"].ge(limits[2]))


def transfer(points):
    results = []
    for (site, rate), frame in points.groupby(["site", "p_review"], sort=False):
        candidate = frame["candidate"].iloc[0]
        for menu, methods in (("candidate", frame["policy"].eq(candidate)),
                              ("control", frame["policy"].ne(candidate))):
            early = frame[methods & frame["window"].eq("early")].sort_values(
                ["reviews", "net", "gross_pct", "policy", "coverage"],
            )
            late = frame[methods & frame["window"].eq("late")].set_index("choice")
            assert set(early["choice"]) == set(late.index) and late.index.is_unique
            for limits in product(frontier.NET, frontier.GROSS, frontier.VALUE):
                eligible = early[within_limits(early, limits)]
                hindsight = late[within_limits(late, limits)]
                entry = dict(
                    site=site, p_review=rate, menu=menu, net_limit=limits[0],
                    gross_limit=limits[1], value_floor=limits[2],
                    early_feasible=not eligible.empty,
                    late_hindsight_feasible=not hindsight.empty,
                    late_hindsight_reviews=hindsight["reviews"].min(),
                )
                if not eligible.empty:
                    choice = eligible.iloc[0]["choice"]
                    replay = late.loc[[choice]]
                    entry.update(
                        locked_choice=choice,
                        late_pass=bool(within_limits(replay, limits).iloc[0]),
                        **{f"late_{key}": replay.iloc[0][key]
                           for key in ("reviews", "net", "gross_pct", "auto_value_pct")},
                    )
                results.append(entry)
    return pd.DataFrame(results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--cohorts", type=Path)
    source.add_argument("--window-metrics", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.cohorts:
        frontier.SUCCESS = SUCCESS
        points = pd.concat(
            [evaluate_site(args.cohorts / site) for site in SITES],
            ignore_index=True,
        )
        points.to_csv(args.out / "window_metrics.csv", index=False)
    else:
        points = pd.read_csv(args.window_metrics, float_precision="round_trip")
    result = transfer(points)
    result.to_csv(args.out / "budget_transfers.csv", index=False)


if __name__ == "__main__":
    main()
