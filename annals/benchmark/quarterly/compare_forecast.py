"""Assess like-for-like forecasts and allocation at the original operating point."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'exact_workload'),str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from additive_exact import find_additive
from quantile_review import Risk, Solution, solve
from run import thresholds, options
from replay import cash_metrics, passes


def evaluate(job):
    path,month=job
    with np.load(path) as data:
        pick=data['month']==month
        c,m,t,q=(data[k][pick] for k in ('cents','proposal','targets','posterior'))
    n=len(c)
    mode=path.parent.name
    site=path.name.removesuffix('-choices.npz')
    caps=5.,8.,40.
    p=.9
    risk=Risk(c,m,t,q,p)
    groups,span,menus=thresholds(c,np.sum(q*(t==m[:,None]),axis=1))
    score=options(risk,menus,groups,caps)
    exact,roster=find_additive(risk,groups,caps,(span[0],min(span[1],span[0]+50)))
    additive=(Solution(roster,exact,True,'optimal',0,0.) if roster is not None
              else solve(risk,groups,caps,span,seconds=13.,use_gross=True))
    chosen=[r for r in score.values() if r is not None]
    if additive.review is not None:
        chosen.append(additive.review)
    seed=min(chosen,key=lambda r:(int(r.sum()),*risk.metrics(r)),default=None)
    if seed is not None and seed.sum()==span[0]:
        direct=Solution(seed,span[0],True,'optimal',0,0.)
    else:
        direct=solve(risk,groups,caps,span,seconds=17.,incumbent=seed)
    arms=[('additive',additive.review,additive.minimum,additive.status),('bucket',direct.review,direct.minimum,direct.status)]
    for k in ('confidence_fine','money_fine'):
        arms.append((k,score[k],None,'ranked' if score[k] is not None else 'no_roster'))
    truth=np.load(path.with_name(f'{site}-evaluation.npy'))[pick]
    out=[]
    for arm,roster,minimum,status in arms:
        stats=dict(site=site,month=month,n=n,scorer=mode,allocation=arm,lower=minimum,status=status)
        if roster is not None:
            actual=cash_metrics(c,m,truth,~roster,p)
            expect=risk.metrics(roster)
            net_expect=2*expect[1] if arm=='additive' else expect[0]
            stats.update(review=int(roster.sum()),valid_proxy=bool(passes(actual,*caps)),
                         net_est=net_expect,gross_est=expect[1],value=actual[2],net_observed=actual[0],gross_observed=actual[1])
        out.append(stats)
    print(site,month,mode,[(x['allocation'],x.get('review'),x.get('valid_proxy')) for x in out[:2]],flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--site',nargs='+')
    parser.add_argument('--months',type=int,nargs='+')
    parser.add_argument('--out',type=Path,default=Path('forecast-workload.csv'))
    args=parser.parse_args()
    jobs=[]
    for pathway in sorted(args.cache.glob('*/*-choices.npz')):
        if args.site and pathway.name.removesuffix('-choices.npz') not in args.site:
            continue
        with np.load(pathway) as data:
            jobs.extend((pathway,int(month)) for month in np.unique(data['month'])
                        if not args.months or month in args.months)
    rows=[]
    with ProcessPoolExecutor(args.jobs) as pool:
        for group in pool.map(evaluate,jobs):
            rows.extend(group)
            pd.DataFrame(rows).to_csv(args.out,index=False,float_format='%.9g')
