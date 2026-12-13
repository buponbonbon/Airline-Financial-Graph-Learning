"""Resolve the sole remaining hard-cap case using its valid roster lower bound."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import HERE, load_rusko
from replay_holdout import THRESHOLDS, verify_seal


def main(benchmark,root):
    out = root/'results'
    verify_seal(root)
    kit = load_rusko(benchmark).benchmark(benchmark)
    from pricing import Master,Risk,cases,load_compiled

    lp = pd.read_csv(root/'signed-failure-bounds.csv')
    primary = pd.read_csv(out/'capped-forecast.csv').query('method=="capped_path"')
    key = ['arm','site','month','cap']
    eligible = primary.merge(lp,on=key,suffixes=('_master','_lp')).query(
        'status_master=="bounded" and status_lp=="relaxation_feasible"')
    data = []
    rosters = {}
    for row in eligible.itertuples():
        _,c,p,t,q = kit.cap.get_inputs(root/'choices'/row.arm,row.site,row.month)
        risk = Risk(c,p,t,q,1.)
        bridge = load_compiled()
        support = cases(c,p,t,q,bridge)
        lower,upper = max(len(c)-round(.8*len(c)),int(np.ceil(row.lower_lp-1e-6))),len(c)-round(.2*len(c))
        options = []
        with np.load(out/'expected-rosters.npz') as f:
            name = f'{row.arm}-{row.site}-{row.month}-additive'
            if name in f and f[name].sum()<=upper:
                r = f[name]
                seed = Master(support,risk,row.cap,THRESHOLDS,span=(int(r.sum()),int(r.sum())))
                seed.lo[:len(c)] = r.astype(float)
                seed.hi[:len(c)] = r.astype(float)
                fixed = seed.solve(22.)
                options.append(('fixed_expected_roster',fixed))
        master = Master(support,risk,row.cap,THRESHOLDS,span=(lower,upper))
        options.append(('lower_bound_seeded_master',master.solve(65.)))
        for name,result in options:
            code = f'{row.arm}-{row.site}-{row.month}-{row.cap}-{name}'
            data.append(dict(arm=row.arm,site=row.site,month=row.month,cap=row.cap,method=name,
                             status=result.status,lower=result.lower,upper_net=result.upper_risk,
                             work=None if result.roster is None else int(result.roster.sum()),
                             key=code,rounds=result.rounds))
            if result.roster is not None:
                rosters[code] = result.roster
            print(data[-1],flush=True)
    pd.DataFrame(data).to_csv(out/'remaining-exact.csv',index=False)
    np.savez_compressed(out/'remaining-rosters.npz',**rosters)
    with (out/'remaining.sha256').open('w') as proof:
        for f in ('remaining-exact.csv','remaining-rosters.npz'):
            print(sha256((out/f).read_bytes()).hexdigest(),f,sep='  ',file=proof)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=HERE)
    args = parser.parse_args()
    main(args.benchmark.resolve(),args.root)
