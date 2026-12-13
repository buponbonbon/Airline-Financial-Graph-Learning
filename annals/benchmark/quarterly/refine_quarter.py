"""Construct a smaller certified roster by pruning a feasible additive solution."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'exact_workload'),str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from quantile_review import Risk, deciles, solve
from replay import cash_metrics, passes


def prune(risk, groups, initial, caps, minimum):
    """Keep every deletion feasible under the original per-stratum counting rule."""
    n=risk.n
    k=len(groups)
    length=np.array([len(g) for g in groups])
    group_for=np.empty(n,dtype=int)
    for idx,g in enumerate(groups):
        group_for[g]=idx
    roster=initial.copy()
    count=int(roster.sum())
    group_counts=np.bincount(group_for[roster],minlength=k)
    while count>minimum:
        remaining=count-1
        # Use integer products so equality at a quota endpoint is exact.
        projected=group_counts[None,:]*n-length*remaining
        permitted=np.max(np.abs(projected-n*np.eye(k,dtype=int)),axis=1)<=n
        eligible=np.flatnonzero(roster&permitted[group_for])
        if not len(eligible):
            return roster
        change=-risk.success*risk.linear_risk.copy()
        for bucket in risk.buckets:
            _,threshold=bucket.separation(roster)
            if threshold is not None:
                change+=bucket.cut(threshold)[1]
        indices=eligible[np.lexsort((eligible,risk.gross[eligible],-change[eligible]))]
        origin=risk.metrics(roster)
        moved=False
        for i in indices:
            if origin[0]-change[i]>caps[0]+1e-8:
                break
            if origin[1]+risk.success*risk.gross[i]>caps[1]+1e-8:
                continue
            roster[i]=False
            if passes(risk.metrics(roster),*caps):
                group_counts[group_for[i]]-=1
                count=remaining
                moved=True
                break
            roster[i]=True
        if not moved:
            return roster
    return roster


def study(arg):
    path,success,net=arg
    with np.load(path) as f:
        values=[f[x] for x in ('cents','proposal','targets','posterior')]
    c,m,t,p=values
    risk=Risk(c,m,t,p,success)
    n=len(c)
    span=n-round(.8*n),n-round(.2*n)
    groups=deciles(c)
    caps=net,8.,40.
    additive=solve(risk,groups,caps,span,seconds=70.,use_gross=True)
    best=prune(risk,groups,additive.review,caps,span[0]) if additive.review is not None else None
    exact=solve(risk,groups,caps,span,seconds=100.,incumbent=best)
    if exact.review is not None:
        best=exact.review
    truth=np.load(path.with_name(path.name.replace('-choices.npz','-evaluation.npy')))
    data=dict(cohort=path.name.removesuffix('-choices.npz'),n=n,success=success,net_cap=net)
    rows=[]
    for name,r,info in [('exact_additive',additive.review,additive),('refined_bucket',best,exact)]:
        row=dict(**data,method=name,lower=info.minimum,status=info.status)
        if r is not None:
            actual=cash_metrics(c,m,truth,~r,success)
            row.update(reviews=int(r.sum()),net_eval=actual[0],gross_eval=actual[1],
                       value=actual[2],valid_proxy=bool(passes(actual,*caps)))
        rows.append(row)
    print(rows,flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--out',type=Path,default=Path('quarter-refined.csv'))
    args=p.parse_args()
    jobs=[(path,s,n) for path in sorted(args.directory.glob('*-choices.npz')) for s,n in ((.9,10.),(1.,5.))]
    output=[]
    with ProcessPoolExecutor(args.jobs) as pool:
        for row in pool.map(study,jobs):
            output.extend(row)
            pd.DataFrame(output).to_csv(args.out,index=False,float_format='%.8g')
