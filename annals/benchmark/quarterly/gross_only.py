"""Test a favorable gross-only additive comparator at the demonstrated workload."""

import argparse
from pathlib import Path
import sys

import numpy as np

BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from quantile_review import Risk, deciles, solve
from replay import cash_metrics, passes


def compare(path,count,net,success):
    with np.load(path) as arrays:
        c,m,t,q=(arrays[k] for k in ('cents','proposal','targets','posterior'))
    risk=Risk(c,m,t,q,success)
    g=deciles(c)
    # Optimize summed expected wrong-period value at the target workload.
    # A synthetic net cap of 16% gives no restriction beyond gross <= 8%.
    result=solve(risk,g,(16.,8.,40.),(count,count),seconds=45.,use_gross=True,fixed_band=(40.,100.))
    summary={'cohort':path.name,'count':count,'success':success,'net_cap':net,
             'gross_only_status':result.status,'actual_count':None}
    if result.review is not None:
        conditional=risk.metrics(result.review)
        known=np.load(path.with_name(path.name.replace('-choices.npz','-evaluation.npy')))
        seen=cash_metrics(c,m,known,~result.review,success)
        summary.update(actual_count=int(result.review.sum()),expected_net=float(conditional[0]),
                       expected_gross=float(conditional[1]),automated_value=float(conditional[2]),
                       actual_net=float(seen[0]),actual_gross=float(seen[1]),
                       passes_bucket=bool(passes(conditional,net,8.,40.)),
                       passes_replay=bool(passes(seen,net,8.,40.)))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',type=Path)
    p.add_argument('count',type=int)
    p.add_argument('--net',type=float,default=10.)
    p.add_argument('--success',type=float,default=.9)
    a=p.parse_args()
    print(compare(a.cohort,a.count,a.net,a.success))
