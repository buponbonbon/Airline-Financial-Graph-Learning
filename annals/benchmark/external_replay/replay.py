"""Replay shared review rosters on unseen municipal voucher archives."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dependence_bound import comovement_upper
from economic_frontier import GROSS, NET, VALUE

FIELDS = ('Tositenumero', 'Toimittajan Y-tunnus', 'Laskun pvm', 'Tositepvm', 'Tiliöity summa ALV0')
OFFSETS = np.arange(-6, 7)
TEMPERATURES = (.65, .8, 1, 1.25, 1.6, 2)
COVERAGES = np.arange(2, 9) / 10
YEARS = (2023, 2024, 2025)
MONTHS = range(1, 10)
RULES = ('pooled', 'hybrid', 'one_step')


def source_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip().removesuffix('.0')
    for form in ('%Y-%m-%d', '%Y%m%d', '%d/%m/%Y', '%d.%m.%Y'):
        try:
            return datetime.strptime(text[:10], form).date()
        except ValueError:
            continue
    return None


def signed_cents(value):
    text = str(value).strip().replace(' ', '').replace('\u00a0', '').replace(',', '.')
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return int((number * 100).to_integral_value()) if number.is_finite() else None


def projected_rows(rows, path):
    for _, row in zip(range(12), rows):
        columns = [str(value).strip() for value in row]
        if all(name in columns for name in FIELDS):
            indices = [columns.index(name) for name in FIELDS]
            break
    else:
        raise ValueError(f'Expected fields missing in {path.name}')
    for row in rows:
        if any(value not in ('', None) for value in row):
            if len(row) <= max(indices):
                yield tuple(None for _ in indices)
            else:
                yield tuple(row[i] for i in indices)


def archive_rows(path):
    if path.suffix == '.csv':
        with path.open(encoding='cp1252', newline='') as source:
            yield from projected_rows(csv.reader(source, delimiter=';'), path)
    else:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            if len(workbook.worksheets) != 1:
                raise ValueError(f'Expected one data sheet in {path.name}')
            yield from projected_rows(iter(workbook.worksheets[0].values), path)
        finally:
            workbook.close()


def year_cases(archives, year):
    counts = Counter()
    vouchers = defaultdict(list)
    invalid = set()
    for path in archives:
        for voucher, supplier, issue, booked, money in archive_rows(path):
            counts['input_rows'] += 1
            key = (str(voucher).strip(), str(supplier).strip())
            if any(k in ('', 'None', '-', '#N/A') for k in key):
                counts['missing_key_rows'] += 1
                continue
            issue, booked, cents = source_date(issue), source_date(booked), signed_cents(money)
            if issue is None or booked is None or cents is None:
                invalid.add(key)
                counts['invalid_date_amount_rows'] += 1
                continue
            vouchers[key].append((issue, 12 * booked.year + booked.month - 1, cents))
    cases = []
    counts['invalid_vouchers'] = len(invalid)
    for key, lines in sorted(vouchers.items()):
        if key in invalid:
            continue
        issues, reference_months, amounts = zip(*lines)
        if len(set(issues)) != 1 or len(set(reference_months)) != 1:
            counts['inconsistent_vouchers'] += 1
            continue
        issue = issues[0]
        if issue.year != year or (year == 2025 and issue.month not in MONTHS):
            counts['outside_issue_window_vouchers'] += 1
            continue
        value = sum(amounts)
        if value == 0:
            counts['zero_value_vouchers'] += 1
            continue
        cases.append((issue, reference_months[0], value))
    df = pd.DataFrame(cases, columns=['issue', 'reference', 'cents'])
    df['issue'] = pd.to_datetime(df['issue'])
    counts['retained_vouchers'] = len(df)
    counts['issue_equals_reference_month'] = int(np.sum(
        (12 * df.issue.dt.year + df.issue.dt.month - 1) == df.reference
    ))
    return df, counts


def features(data):
    issue, cents = data.issue.dt, data.cents.to_numpy()
    angle = issue.month * (2 * np.pi / 12)
    return np.column_stack(
        [issue.day, issue.days_in_month - issue.day, issue.dayofweek, issue.is_month_end,
         np.sin(angle), np.cos(angle), np.log1p(np.abs(cents)), np.sign(cents)]
    )


def issue_serial(data):
    return (12 * data.issue.dt.year + data.issue.dt.month - 1).to_numpy()


def scaled_probabilities(raw, temp):
    return softmax(np.log(np.maximum(raw, 1e-12)) / temp, axis=1)


def fit_predictions(train, development, evaluation_features):
    def observed_offset(data):
        return (data.reference.to_numpy() - issue_serial(data)).clip(OFFSETS[0], OFFSETS[-1])

    model = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=15, min_samples_leaf=100,
        early_stopping=False, l2_regularization=1, random_state=716,
    )
    offsets = observed_offset(train)
    if len(np.unique(offsets)) < 2:
        raise ValueError('Degenerate training outcomes')
    model.fit(features(train), offsets)

    def distribution(cases):
        raw = np.zeros((len(cases), len(OFFSETS)))
        raw[:, model.classes_ - OFFSETS[0]] = model.predict_proba(features(cases))
        return raw

    dev_raw = distribution(development)
    dev_index = observed_offset(development) - OFFSETS[0]
    row = np.arange(len(development))
    losses = [-np.log(scaled_probabilities(dev_raw, t)[row, dev_index]).mean()
              for t in TEMPERATURES]
    temp = TEMPERATURES[int(np.argmin(losses))]
    raw = distribution(evaluation_features)
    prediction_index = raw.argmax(axis=1)
    confidence = scaled_probabilities(raw, temp)[np.arange(len(raw)), prediction_index]
    return issue_serial(evaluation_features) + OFFSETS[prediction_index], confidence, temp


def candidate_rosters(cents, confidence):
    groups = np.array_split(np.argsort(np.abs(cents), kind='stable'), 10)
    ranked = [g[np.argsort(-confidence[g], kind='stable')] for g in groups]
    ends = np.cumsum([len(g) for g in groups])
    rosters = np.zeros((len(COVERAGES), len(cents)), dtype=bool)
    for j, share in enumerate(COVERAGES):
        target = int(np.rint(share * len(cents)))
        quotas = np.diff(np.r_[0, np.rint(target * ends / len(cents)).astype(int)])
        for group, quota in zip(ranked, quotas):
            rosters[j, group[:quota]] = True
        assert rosters[j].sum() == target
    return rosters


def cash_metrics(cents, prediction, reference, automatic, success):
    value = np.abs(cents).sum()
    wrong = prediction != reference
    wrong_cents = cents[wrong].astype(float)
    move = np.r_[wrong_cents, -wrong_cents]
    _, buckets = np.unique(np.r_[prediction[wrong], reference[wrong]], return_inverse=True)
    fixed = np.tile(automatic[wrong], 2)
    width = buckets.max(initial=-1) + 1

    def sum_by_bucket(mask, weights):
        return np.bincount(buckets[mask], weights=weights[mask], minlength=width)

    base = sum_by_bucket(fixed, move)
    positive = sum_by_bucket(~fixed & (move > 0), move)
    negative = sum_by_bucket(~fixed & (move < 0), -move)
    failure = 1 - success
    gross = np.abs(wrong_cents) @ np.where(automatic[wrong], 1, failure)
    net = min(2 * gross, comovement_upper(base, positive, negative, success).sum())
    return np.array([net, gross, np.abs(cents[automatic]).sum()]) * (100 / value)


def passes(metrics, net, gross, value):
    slack = 1e-10
    return ((metrics[..., 0] <= net + slack) & (metrics[..., 1] <= gross + slack)
            & (metrics[..., 2] >= value - slack))


def select_rules(pooled, monthly, reviews, profile):
    ordered = np.lexsort((np.arange(len(reviews)), pooled[:, 1], pooled[:, 0], reviews))
    feasible = passes(pooled, *profile)
    options = ordered[feasible[ordered]]
    if not len(options):
        return None
    baseline = options[0]
    stable = passes(monthly, *profile).all(axis=0)
    eligible = options[stable[options]]
    hybrid = eligible[0] if len(eligible) else baseline
    one_step = baseline - 1 if baseline > 0 and feasible[baseline - 1] else baseline
    return baseline, hybrid, one_step


def replay(site, evaluation, prediction, score):
    issue = evaluation.issue.dt.month.to_numpy()
    cents = evaluation.cents.to_numpy()
    reference = evaluation.reference.to_numpy()
    masks = {m: issue == m for m in sorted(set(issue))}
    if sum(m >= 3 and sum(earlier < m for earlier in masks) >= 2 for m in masks) < 6:
        raise ValueError(f'Too few evaluable site-months for {site}')
    rosters = np.zeros((len(COVERAGES), len(issue)), dtype=bool)
    for use in masks.values():
        rosters[:, use] = candidate_rosters(cents[use], score[use])

    def measure(use, success):
        return np.asarray([
            cash_metrics(cents[use], prediction[use], reference[use], a[use], success)
            for a in rosters
        ])

    decisions, points = [], []
    for success in (.9, 1.):
        monthly = {m: measure(use, success) for m, use in masks.items()}
        for gap in (0, 1):
            for month, use in masks.items():
                historical = [m for m in masks if m < month - gap]
                if month < 3 or len(historical) < 2:
                    continue
                history = np.isin(issue, historical)
                pooled = measure(history, success)
                earlier = np.stack([monthly[m] for m in historical])
                latest = monthly[month]
                reviews_before = history.sum() - rosters[:, history].sum(axis=1)
                reviews_after = use.sum() - rosters[:, use].sum(axis=1)
                for j, share in enumerate(COVERAGES):
                    points.append(dict(site=site, month=month, gap=gap, success=success,
                                       share=share, case_count=int(use.sum()),
                                       earlier_reviews=reviews_before[j],
                                       next_reviews=reviews_after[j],
                                       pooled_net=pooled[j, 0], pooled_gross=pooled[j, 1],
                                       pooled_value=pooled[j, 2], next_net=latest[j, 0],
                                       next_gross=latest[j, 1], next_value=latest[j, 2],
                                       maximum_earlier_net=earlier[:, j, 0].max(),
                                       maximum_earlier_gross=earlier[:, j, 1].max(),
                                       minimum_earlier_value=earlier[:, j, 2].min()))
                for profile in product(NET, GROSS, VALUE):
                    chosen = select_rules(pooled, earlier, reviews_before, profile)
                    net, gross, value = profile
                    row = dict(site=site, month=month, gap=gap, success=success,
                               net_cap=net, gross_cap=gross, value_floor=value,
                               case_count=int(use.sum()), issued=chosen is not None,
                               hindsight=bool(passes(latest, *profile).any()))
                    for name, j in zip(RULES, chosen or (None,) * len(RULES)):
                        row[f'{name}_pass'] = bool(chosen is not None and passes(latest[j], *profile))
                        row[f'{name}_share'] = COVERAGES[j] if chosen is not None else np.nan
                        row[f'{name}_reviews'] = reviews_after[j] if chosen is not None else np.nan
                    decisions.append(row)
    return decisions, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('raw'))
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('manifest.csv'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    archives = defaultdict(lambda: defaultdict(list))
    with args.manifest.open(newline='') as handle:
        for entry in csv.DictReader(handle):
            path = args.raw / entry['file']
            if sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError(f'Changed archive: {path.name}')
            archives[entry['site']][int(entry['year'])].append(path)

    all_decisions, all_points, audit = [], [], []
    for site, files in sorted(archives.items()):
        data = []
        for year in YEARS:
            cases, counts = year_cases(sorted(files[year]), year)
            data.append(cases)
            audit.append(dict(site=site, release_year=year, **counts))
        predictions, confidence, temp = fit_predictions(data[0], data[1], data[2].drop(columns='reference'))
        case_value = np.abs(data[2].cents.to_numpy())
        menus = {'confidence': confidence, 'monetary': -case_value * (1 - confidence)}
        for menu, score in menus.items():
            decisions, points = replay(site, data[2], predictions, score)
            all_decisions.extend(dict(menu=menu, **row) for row in decisions)
            all_points.extend(dict(menu=menu, **row) for row in points)
        print(site, [len(frame) for frame in data], 'temperature', temp, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in [('audited_counts', audit), ('decisions', all_decisions), ('points', all_points)]:
        frame = pd.DataFrame(records)
        if name == 'audited_counts':
            frame = frame.fillna(0)
        frame.to_csv(
            args.out / f'{name}.csv', index=False, float_format='%.12g'
        )


if __name__ == '__main__':
    main()
