"""Bound the additive optimum by exact count and amount-decile quotas."""

import argparse
from pathlib import Path

import numpy as np

from witness_cuts import Risk, deciles


def max_saved_by_count(weights, groups, count):
    """Maximize summed gain at an exact count, omitting the value floor."""
    n=len(weights)
    chosen=np.zeros(n,dtype=bool)
    optional=[]
    for group in groups:
        quota_numerator=len(group)*count
        lower=max(0,(quota_numerator+n-1)//n-1)
        upper=min(len(group),quota_numerator//n+1)
        order=group[np.argsort(-weights[group],kind="stable")]
        chosen[order[:lower]]=True
        optional.extend(order[lower:upper])
    remaining=count-int(chosen.sum())
    if not 0<=remaining<=len(optional):
        raise ValueError("Inconsistent decile partitions")
    optional=np.asarray(optional,dtype=int)
    order=optional[np.argsort(-weights[optional],kind="stable")]
    chosen[order[:remaining]]=True
    return chosen


def find_additive(risk, groups, caps, span):
    net,gross,value=caps
    for count in range(span[0],span[1]+1):
        roster=max_saved_by_count(risk.gross,groups,count)
        risk_gross=risk.gross@(1-risk.success*roster)
        if risk_gross>min(net/2,gross)+1e-9:
            continue
        auto_value=risk.absval@(1-roster)
        return count,roster if auto_value>=value-1e-9 else None
    return None,None


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache",type=Path)
    arg.add_argument("month",type=int)
    args=arg.parse_args()
    with np.load(args.cache) as data:
        case=data["month"]==args.month
        cents,proposal,targets,posterior=(data[name][case] for name in
                                           ("cents","proposal","targets","posterior"))
    risk=Risk(cents,proposal,targets,posterior,.9)
    floor,roster=find_additive(risk,deciles(cents),(5.,8.,40.),(0,len(cents)-round(.2*len(cents))))
    print(dict(lower=floor,upper=None if roster is None else int(roster.sum()),
               gross=None if roster is None else float(risk.gross@(1-.9*roster)),
               value=None if roster is None else float(risk.absval@(1-roster))))
