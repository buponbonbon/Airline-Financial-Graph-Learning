"""Attempt to close unresolved Kuopio certificates using fractional anchors."""

import argparse
import csv
from pathlib import Path

import numpy as np

from sign_pricing import Pricing
from witness_cuts import Problem, Risk, make_cut, solve_lower


def run(cache, months, max_auto):
    for month in months:
        with np.load(cache) as data:
            group=data["month"]==month
            values=[data[k][group] for k in ("cents","proposal","targets","posterior")]
        n=len(values[0])
        risk=Risk(*values,.9)
        full=Problem(*values)
        span=n-round(max_auto*n),n-round(.2*n)
        cuts=[]
        pricing=Pricing(full,values[0],.9,4)
        gamma=None
        for step in range(3):
            roster,lower,status=solve_lower(values[0],risk,full,cuts,seconds=5.,initial_span=span,relax=True)
            stats=dict(month=month,step=step,master=status)
            if roster is None:
                yield stats
                break
            estimate=pricing.evaluate(roster,gamma=gamma,seconds=30.)
            gamma=estimate.gamma
            stats.update(oracle_lower=estimate.lower, oracle_upper=estimate.upper, tail=estimate.tail_error)
            if gamma is not None:
                cut=make_cut(full,values[0],gamma,.9,top=4)
                stats['cut_value']=float(cut.value(roster))
                cuts.append(cut)
            yield stats
            if gamma is None or stats['cut_value']<=5.+1e-7:
                break
        if cuts:
            roster,lower,status=solve_lower(values[0],risk,full,cuts,seconds=60.,initial_span=span)
            yield dict(month=month,step='integer',master=status,review_lower=lower,trial_reviews=None if roster is None else int(roster.sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('months',type=int,nargs='+')
    p.add_argument('--max-auto',type=float,default=.8)
    args=p.parse_args()
    rows=[]
    for row in run(args.cache,args.months,args.max_auto):
        print(row,flush=True)
        rows.append(row)
        fields=list(dict.fromkeys(k for el in rows for k in el))
        with args.out.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
