"""Separate solver limits, forecast constraints, and reference-informed feasibility."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import rusko


def retry(job):
    dirs, root, month, cap = job
    kit = rusko.benchmark(root)
    output = kit.cap.job((dirs.choices, 'rusko', month, 5., cap, 90., 12., False, False, False))
    return output[-1]


def minimum_forecast_gross(job):
    dirs, root, month = job
    kit = rusko.benchmark(root)
    from quantile_review import Risk, base_constraints
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    _, cents, proposal, targets, probs = kit.cap.get_inputs(dirs.choices, 'rusko', month)
    groups, span, _ = kit.expected.thresholds(cents, (probs*(targets==proposal[:,None])).sum(axis=1))
    risk = Risk(cents, proposal, targets, probs, 1.)
    # Zero failed reviews attain this optimistic forecast-gross bound for both K values.
    a, lower, upper = base_constraints(risk, groups, *span, np.inf, 40., None)
    cost = -risk.gross
    sol = milp(cost, bounds=Bounds(0.,1.), constraints=LinearConstraint(csr_matrix(a),lower,upper))
    if not sol.success:
        raise ArithmeticError(f'Risk-independent classification failed: {sol.message}')
    return dict(month=month, optimistic_forecast_gross_lb_pct=float(sol.fun+risk.gross.sum()))


def hindsight(job):
    dirs, root, month = job
    kit = rusko.benchmark(root)
    from guarded import Oracle, optimize
    from quantile_review import deciles

    truth = np.load(dirs.labels / 'rusko-evaluation.npy')
    selected, cents, proposal, _, _ = kit.cap.get_inputs(dirs.choices, 'rusko', month)
    n = len(cents)
    groups = deciles(cents)
    oracle = Oracle(cents, proposal, truth[selected])
    sizes = sorted({n-round(n*r) for r in np.linspace(.2,.8,13)}, reverse=True)
    records = []
    for cap in (1,3):
        for add in (True,False):
            lo, hi, status, cuts = optimize(oracle, sizes, groups, cap, add, seconds=25.)
            records.append(dict(month=month, n=n, cap=cap, method='additive' if add else 'signed',
                                lower=lo, verified_work=hi, status=status, cuts=cuts))
    print(month,[(r['cap'],r['method'],r['verified_work'],r['status']) for r in records],flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('forecast','hindsight'))
    parser.add_argument('--benchmark',type=Path,required=True)
    parser.add_argument('--folder',type=Path,default=rusko.HERE)
    p = parser.parse_args()
    dirs = SimpleNamespace(**{d:p.folder/d for d in ('choices','labels')},out=p.folder/'results')
    root = p.benchmark.resolve()
    if p.stage == 'forecast':
        partials = pd.read_csv(dirs.out/'capped-forecast.csv').query(
            'method == "capped_path" and status == "bounded"')
        with ProcessPoolExecutor(2) as pool:
            retries = pool.map(retry, [(dirs,root,row.month,row.cap) for row in partials.itertuples()])
            bounds = pool.map(minimum_forecast_gross,[(dirs,root,m) for m in rusko.MONTHS])
            df = pd.DataFrame(bounds)
            df.to_csv(dirs.out/'gross-diagnostic.csv',index=False,float_format='%.12g')
            rows, rosters = [], {}
            for row,r in retries:
                rows.append(row)
                if r is not None:
                    rosters[f"rusko-{row['month']}-{row['cap']}-capped_path"] = r
            pd.DataFrame(rows).to_csv(dirs.out/'capped-retry.csv',index=False,float_format='%.12g')
            np.savez_compressed(dirs.out/'capped-retry-rosters.npz',**rosters)
        with (dirs.out/'retry.sha256').open('w') as lock:
            for f in ('capped-retry.csv','capped-retry-rosters.npz','gross-diagnostic.csv'):
                h = rusko.sha256((dirs.out/f).read_bytes()).hexdigest()
                print(h,f,sep='  ',file=lock)
        print(df.to_string(index=False),flush=True)
    else:
        if not (dirs.out/'holdout-diagnostics.csv').exists():
            raise ValueError('Evaluate the sealed forecast outputs before the hindsight diagnostic')
        for line in (dirs.out/'retry.sha256').read_text().splitlines():
            h, f = line.split()
            rusko.check_file(dirs.out/f,h)
        kit = rusko.benchmark(root)
        from guarded import Oracle
        forecast = pd.read_csv(dirs.out/'capped-retry.csv')
        truth = np.load(dirs.labels/'rusko-evaluation.npy')
        with np.load(dirs.out/'capped-retry-rosters.npz') as locked:
            for row in forecast.itertuples():
                key = f"rusko-{row.month}-{row.cap}-capped_path"
                if key in locked:
                    take,c,p,_,_ = kit.cap.get_inputs(dirs.choices,'rusko',row.month)
                    roster = locked[key]
                    assert int(roster.sum()) == row.work
                    oracle = Oracle(c,p,truth[take])
                    net,gross = oracle.net_cut(roster,row.cap)[0],oracle.gross_cut(roster,row.cap)[0]
                    forecast.loc[row.Index,['archive_net','archive_gross','archive_pass']] = (
                        net,gross,bool(net<=5+1e-7 and gross<=8+1e-7))
        forecast.to_csv(dirs.out/'capped-retry-evaluation.csv',index=False,float_format='%.12g')
        with ProcessPoolExecutor(2) as pool:
            records = [r for batch in pool.map(hindsight,[(dirs,root,m) for m in rusko.MONTHS]) for r in batch]
        pd.DataFrame(records).to_csv(dirs.out/'hindsight.csv',index=False)


if __name__=='__main__':
    main()
