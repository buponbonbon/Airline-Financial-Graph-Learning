"""Try joint quota-preserving moves around an additive forecast-only incumbent."""

import argparse
from pathlib import Path
import sys

import numpy as np

BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'exact_workload'),str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from additive_exact import max_saved_by_count
from quantile_review import Risk, deciles, solve
from replay import cash_metrics, passes


def slope(risk, roster):
    weight=risk.success*risk.linear_risk.copy()
    for bucket in risk.buckets:
        _,theta=bucket.separation(roster)
        if theta is not None:
            weight-=bucket.cut(theta)[1]
    return weight


def search(path, success, net, seconds):
    with np.load(path) as f:
        values=[f[x] for x in ('cents','proposal','targets','posterior')]
    c,m,t,q=values
    risk=Risk(c,m,t,q,success)
    n=len(c)
    groups=deciles(c)
    span=n-round(.8*n),n-round(.2*n)
    caps=net,8.,40.
    base=solve(risk,groups,caps,span,seconds=seconds,use_gross=True)
    if base.review is None:
        print(dict(cohort=path.name,kind='no_incumbent',status=base.status,lower=base.minimum),flush=True)
        return
    best=base.review
    for sweep in range(3):
        w=slope(risk,best)
        old_count=int(best.sum())
        value=risk.absval
        discounts=(0.,.025,.05,.10,.15,.2,.25,.3,.35,.4,.45,.5,.6)
        incumbency=np.maximum(.0005,np.quantile(np.abs(w),.90))*np.array((.001,.015,.05,.15,.5,1,5,100))
        # Check small count changes exactly; include spaced larger changes up to 10%.
        next_counts=[z for z in set([*range(1,13),*np.ceil(np.linspace(.008,.12,17)*old_count).astype(int)]) if old_count-z>=span[0]]
        best_risk=risk.metrics(best)
        for discount in discounts:
            for penalty in incumbency:
                for count in sorted(next_counts,reverse=True):
                    k=old_count-count
                    if k>=int(best.sum()):
                        continue
                    candidate=max_saved_by_count(w-discount*value+penalty*base.review,groups,k)
                    metrics=risk.metrics(candidate)
                    if passes(metrics,*caps):
                        best,best_risk=candidate,metrics
        if old_count==int(best.sum()):
            break
    truth=np.load(path.with_name(path.name.replace('-choices.npz','-evaluation.npy')))
    actual=cash_metrics(c,m,truth,~best,success)
    print(dict(cohort=path.name,kind='quota_repair',additive=int(base.review.sum()),
          additive_lower=base.minimum,additive_status=base.status,review=int(best.sum()),
          estimated=[float(x) for x in best_risk],observed=[float(x) for x in actual],
          valid_proxy=bool(passes(actual,*caps))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--seconds',type=float,default=25.)
    p.add_argument('--success',type=float,default=.9)
    p.add_argument('--net',type=float,default=10.)
    a=p.parse_args()
    search(a.path,a.success,a.net,a.seconds)
