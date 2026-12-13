"""Verify archived budget decisions without downloading transaction records."""

from pathlib import Path

import numpy as np
import pandas as pd

from replay import RULES, cash_metrics, passes, select_rules


root = Path(__file__).with_name('results')
points = pd.read_csv(root / 'points.csv')
decisions = pd.read_csv(root / 'decisions.csv')
keys = ['menu', 'site', 'month', 'gap', 'success']
requested = ['net_cap', 'gross_cap', 'value_floor']
counts = pd.read_csv(root / 'audited_counts.csv')
assert counts.query('release_year == 2025').retained_vouchers.sum() == 29406

point_groups = points.groupby(keys)
for key, group in decisions.groupby(keys):
    p = point_groups.get_group(key).sort_values('share')
    assert p.case_count.nunique() == 1 and len(p) == 7 and len(group) == 126
    pooled = p[['pooled_net', 'pooled_gross', 'pooled_value']].to_numpy()
    monthly_limits = p[
        ['maximum_earlier_net', 'maximum_earlier_gross', 'minimum_earlier_value']
    ].to_numpy()[None, ...]
    latest = p[['next_net', 'next_gross', 'next_value']].to_numpy()
    prior_reviews = p.earlier_reviews.to_numpy()
    for row in group.to_dict('records'):
        profile = tuple(row[name] for name in requested)
        chosen = select_rules(pooled, monthly_limits, prior_reviews, profile)
        assert row['issued'] == (chosen is not None)
        assert row['hindsight'] == passes(latest, *profile).any()
        if chosen is None:
            assert all(not row[f'{r}_pass'] and np.isnan(row[f'{r}_reviews']) for r in RULES)
            continue
        for name, j in zip(RULES, chosen):
            assert row[f'{name}_pass'] == bool(passes(latest[j], *profile))
            assert row[f'{name}_share'] == p.iloc[j].share
            assert row[f'{name}_reviews'] == p.iloc[j].next_reviews

principal = decisions.query('success == 0.9 and gap == 0 and net_cap == 5 '
                            'and gross_cap == 8 and value_floor == 40')
assert len(principal) == 28
assert not principal.issued.any()
assert principal.query('menu == "confidence"').hindsight.sum() == 3
assert principal.query('menu == "monetary"').hindsight.sum() == 0
cents = np.array([100, -100, 100])
proposal = np.array([2, 2, 2])
truth = np.array([1, 1, 2])
assert np.allclose(cash_metrics(cents, proposal, truth, np.array([True, True, False]), 1),
                   [0, 200 / 3, 200 / 3])
assert np.allclose(cash_metrics(cents, proposal, truth, np.array([True, False, False]), .9),
                   [60, 110 / 3, 100 / 3])
print(f'Verified {len(decisions):,} issued and unissued settings from the aggregate points.')
