"""Run the Rusko publisher extension against the manuscript benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
THRESHOLDS = 5., 8., 40.
MONTHS = range(1, 12)


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def benchmark(root):
    sys.path.extend(str(root / p) for p in ('capped_pricing', 'direct_roster',
                                            'tail_review', 'external_replay'))
    return SimpleNamespace(
        cap=module('capped_replay', root / 'capped_pricing/run.py'),
        expected=module('expected_replay', root / 'direct_roster/run.py'),
        prep=module('prepare_2026', root / 'direct_roster/prepare_2026.py'),
    )


def field_positions(path, fields):
    with path.open('rb') as file:
        book = load_workbook(file, read_only=True, data_only=True)
        try:
            for row in book.active.iter_rows(max_row=12, values_only=True):
                if all(f in row for f in fields):
                    return len(row), tuple(row.index(field) for field in fields)
        finally:
            book.close()
    raise ValueError(f'Expected official header in {path.name}')


def read_2024(path, layout, earlier):
    width, positions = layout
    with path.open('rb') as file:
        book = load_workbook(file, read_only=True, data_only=True)
        try:
            if len(book.worksheets) != 1 or book.active.max_column != width:
                raise ValueError('Headerless release does not match adjacent schemas')
            for i, cells in enumerate(book.active.iter_rows()):
                if not any(cell.value is not None for cell in cells):
                    continue
                v, s, issue, posting, amount = (cells[j] for j in positions)
                if i < 30 and not (v.data_type == 'n' and s.data_type == 's'
                                   and issue.is_date and posting.is_date and amount.data_type == 'n'
                                   and cells[2].value == 'Rusko'
                                   and all(cells[j].value is None for j in (3, 7, 11))):
                    raise ValueError(f'Unexpected column types in headerless release at row {i+1}')
                yield v.value, s.value, issue.value, posting.value, amount.value
        finally:
            book.close()


def check_file(path, fingerprint):
    if sha256(path.read_bytes()).hexdigest() != fingerprint:
        raise ValueError(f'Source or frozen artifact changed: {path}')


def prepare(dirs, kit):
    import replay as earlier

    with (HERE / 'manifest.csv').open(newline='') as source:
        downloads = {int(row['year']): row for row in csv.DictReader(source)}
    files = {year: dirs.raw / rec['file'] for year, rec in downloads.items()}
    for year, path in files.items():
        check_file(path, downloads[year]['sha256'])
    layout = field_positions(files[2023], earlier.FIELDS)
    if layout != field_positions(files[2025], earlier.FIELDS):
        raise ValueError('The adjacent official headers disagree on column positions')

    def source_rows(path):
        if path == files[2024]:
            return read_2024(path, layout, earlier)
        return earlier.archive_rows(path)

    source = SimpleNamespace(archive_rows=source_rows, source_date=earlier.source_date,
                             signed_cents=earlier.signed_cents)
    frames, counts = [], []
    for year in (2023, 2024, 2025):
        df, stats = kit.prep.normalize([files[year]], year, source)
        keep = df.reference.lt(12*(year+1)) if year < 2025 else df.issue.dt.month.le(11)
        frames.append(df.loc[keep].reset_index(drop=True))
        counts.append(dict(year=year, **stats, excluded_by_split=int((~keep).sum()),
                           used_in_split=int(keep.sum())))
    train, dev, late = frames
    truth = late.pop('reference').to_numpy()
    dirs.choices.mkdir(exist_ok=True, parents=True)
    dirs.labels.mkdir(exist_ok=True, parents=True)
    for scorer, proposal, targets, posterior, calibration in kit.prep.predict(train, dev, late, earlier):
        if scorer == 'vendor':
            fit = dict(scorer=scorer, dev_loss=calibration[0], temperature=calibration[1],
                       supplier_shrinkage=calibration[2])
            np.savez_compressed(dirs.choices / 'rusko-choices.npz', month=late.issue.dt.month.to_numpy(),
                                cents=late.cents.to_numpy(), proposal=proposal, targets=targets,
                                posterior=posterior)
            pd.DataFrame([fit]).to_csv(dirs.choices / 'fit.csv', index=False)
            print(fit, flush=True)
    pd.DataFrame(counts).fillna(0).to_csv(dirs.choices / 'source-counts.csv', index=False)
    np.save(dirs.labels / 'rusko-evaluation.npy', truth)
    print(pd.DataFrame(counts).fillna(0).to_string(index=False), flush=True)


def expected_job(task):
    directory, month, seconds = task
    from quantile_review import Risk, TOL, solve

    kit = sys.modules['expected_replay']
    _, cents, proposal, targets, probability = sys.modules['capped_replay'].get_inputs(
        directory, 'rusko', month)
    groups, span, menus = kit.thresholds(cents, np.sum(probability*(targets == proposal[:,None]), axis=1))
    risk = Risk(cents, proposal, targets, probability, .9)
    options = kit.options(risk, menus, groups, THRESHOLDS)
    candidates = [r for name, r in options.items() if name.endswith('_fine') and r is not None]
    additive = solve(risk, groups, THRESHOLDS, span, seconds=seconds, use_gross=True)
    if additive.review is not None:
        candidates.append(additive.review)
    incumbent = min(candidates, key=lambda r: (r.sum(), *risk.metrics(r)[:2]), default=None)
    joint = (solve(risk, groups, THRESHOLDS, span, seconds=seconds, incumbent=incumbent)
             if risk.buckets else additive)
    methods = [(key, options[key], None) for key in ('confidence_fine','money_fine')]
    methods.extend([('gross_exact', additive.review, additive), ('signed_joint', joint.review, joint)])
    result = []
    for name, roster, solution in methods:
        info = kit.measure(name, roster, risk, solution)
        if solution is None:
            info['status'] = 'qualifies' if roster is not None else 'no_qualifying_menu'
        if roster is not None:
            e,g,v = risk.metrics(roster)
            assert e <= 5+TOL and g <= 8+TOL and v >= 40-TOL
            assert span[0] <= roster.sum() <= span[1]
            assert all(abs(roster[d].sum()-len(d)*roster.sum()/len(roster))<=1+TOL for d in groups)
        result.append((dict(site='rusko', month=month, n=len(cents), success=.9, **info), roster))
    print(month, 'expected', [(r['method'],r['status'],r['reviews']) for r,_ in result], flush=True)
    return result


def run_frozen(dirs, kit, cap_seconds, linear_seconds, jobs):
    with ProcessPoolExecutor(jobs) as executor:
        primary = executor.map(kit.cap.job, [
            (dirs.choices, 'rusko', month, 5., k, cap_seconds, linear_seconds, False, False, False)
            for month in MONTHS for k in (1,3)])
        secondary = executor.map(expected_job, [(dirs.choices, mo, linear_seconds) for mo in MONTHS])
        for mode, jobs_results in [('capped',primary), ('expected',secondary)]:
            rows, rosters = [], {}
            for results in jobs_results:
                for row, work in results:
                    keys = ('site', 'month', 'cap', 'method') if mode=='capped' else ('site','month','method')
                    key = '-'.join(str(row[k]) for k in keys)
                    row['key'] = key
                    rows.append(row)
                    if work is not None:
                        rosters[key] = work
                pd.DataFrame(rows).to_csv(dirs.out / f'{mode}-forecast.csv', index=False,
                                          float_format='%.12g')
                np.savez_compressed(dirs.out / f'{mode}-rosters.npz', **rosters)
    names = [f'{mode}-{part}' for mode in ('capped','expected')
             for part in ('forecast.csv','rosters.npz')]
    with (dirs.out/'forecasts.sha256').open('w') as proof:
        artifacts = [(dirs.out / f, f) for f in names]
        artifacts.extend((p, f'choices/{p.name}') for p in sorted(dirs.choices.iterdir()))
        artifacts.extend((HERE/f, f'design/{f}') for f in
                         ('experiment-protocol.md','experiment-lock-utc.txt','manifest.csv','rusko.py'))
        for path, key in artifacts:
            print(sha256(path.read_bytes()).hexdigest(),key,sep='  ',file=proof)


def evaluate(dirs, kit):
    from guarded import Oracle
    import replay

    for line in (dirs.out/'forecasts.sha256').read_text().splitlines():
        fingerprint, key = line.split()
        if key.startswith('choices/'):
            path = dirs.choices / Path(key).name
        elif key.startswith('design/'):
            path = HERE / Path(key).name
        else:
            path = dirs.out / key
        check_file(path, fingerprint)
    known = np.load(dirs.labels/'rusko-evaluation.npy')
    context = {}
    diagnostics = []
    for m in MONTHS:
        subset, cents, proposal, targets, prob = kit.cap.get_inputs(dirs.choices, 'rusko', m)
        actual = known[subset]
        context[m] = cents, proposal, actual
        weights = np.abs(cents)
        wrong = proposal != actual
        diagnostics.append(dict(month=m, n=len(cents), monetary_value_eur=weights.sum()/100,
                                mistakes=int(wrong.sum()), error_value_eur=weights[wrong].sum()/100,
                                out_of_support=int((targets!=actual[:,None]).all(axis=1).sum())))
    pd.DataFrame(diagnostics).to_csv(dirs.out/'holdout-diagnostics.csv', index=False)
    for mode in ('capped','expected'):
        rows = pd.read_csv(dirs.out/f'{mode}-forecast.csv').to_dict('records')
        with np.load(dirs.out/f'{mode}-rosters.npz') as rosters:
            for row in rows:
                key = row['key']
                if key not in rosters:
                    continue
                cents, proposal, truth = context[row['month']]
                roster = rosters[key]
                work = row['work' if mode=='capped' else 'reviews']
                assert int(roster.sum()) == work
                if mode == 'capped':
                    oracle = Oracle(cents, proposal, truth)
                    e = oracle.net_cut(roster, row['cap'])[0]
                    g = oracle.gross_cut(roster, row['cap'])[0]
                    v = float(np.abs(cents[~roster]).sum()/np.abs(cents).sum()*100)
                else:
                    e,g,v = replay.cash_metrics(cents, proposal, truth, ~roster, .9)
                row.update(archive_net=e, archive_gross=g, archive_value=v,
                           archive_pass=bool(e<=5+1e-7 and g<=8+1e-7 and v>=40-1e-7))
        pd.DataFrame(rows).to_csv(dirs.out/f'{mode}-evaluation.csv', index=False, float_format='%.12g')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','freeze','evaluate'))
    p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--raw',type=Path,default=HERE/'raw')
    p.add_argument('--choices',type=Path,default=HERE/'choices')
    p.add_argument('--labels',type=Path,default=HERE/'labels')
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cap-seconds',type=float,default=25.)
    p.add_argument('--linear-seconds',type=float,default=12.)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    kit = benchmark(args.benchmark.resolve())
    if args.stage == 'prepare':
        prepare(args, kit)
    elif args.stage == 'freeze':
        run_frozen(args, kit, args.cap_seconds, args.linear_seconds, args.jobs)
    else:
        evaluate(args, kit)


if __name__ == '__main__':
    main()
