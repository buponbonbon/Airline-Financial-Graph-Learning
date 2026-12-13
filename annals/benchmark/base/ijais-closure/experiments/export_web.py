"""Export a local BPI-backed copy of the static review workbench."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd


def month_label(month):
    return str(np.datetime64("1970-01", "M") + np.timedelta64(int(month), "M"))


def export_web(destination, info, options, pair_month, pair_score, neural_score):
    source = Path(__file__).resolve().parents[1] / "web"
    if destination.resolve() == source:
        raise ValueError("Use a separate directory to keep the synthetic demo intact.")

    rng = np.random.default_rng(4037)
    samples = rng.choice(np.flatnonzero(info.months.to_numpy() > 1), 72, replace=False)
    lookup = dict(list(options[options.id.isin(info.index[samples])].groupby("id")))
    fixtures = {}
    for batch, positions in zip("ABC", np.split(samples, 3)):
        fixtures[batch] = []
        for number, position in enumerate(positions, start=1):
            receipt = info.iloc[position]
            candidates = lookup[receipt.name].sort_values("month")
            fixtures[batch].append({
                "id": f"{batch}-{number:03}",
                "amount": int(receipt.signed_cents),
                "truth": month_label(receipt.reference_month),
                "prediction": month_label(pair_month[position]),
                "confidence": float(pair_score[position]),
                "ai": float(1 - neural_score[position]),
                "receipt": month_label(candidates.loc[candidates.is_receipt, "month"].iloc[0]),
                "candidates": [month_label(month) for month in candidates.month],
                "evidence": [
                    {"month": month_label(row.month), "count": int(row.count), "gap": int(row.min_lag)}
                    if pd.notna(row.count) else
                    {"month": month_label(row.month), "count": 0, "gap": None}
                    for row in candidates.itertuples()
                ],
            })

    destination.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "app.js", "style.css"):
        copyfile(source / name, destination / name)
    payload = json.dumps(fixtures, ensure_ascii=False, allow_nan=False)
    (destination / "fixtures.js").write_text(
        f'globalThis.CLOSE_SOURCE = "bpi";\nglobalThis.CLOSE_FIXTURES = {payload};\n',
        encoding="utf-8",
    )
    print(f"Exported the BPI review demo to {destination}")
