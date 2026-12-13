"""Forecast-only signed and value-preserving search below a control lower bound."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from anchored import evaluate, potentials
from pricing import BENCH, Master, Risk, cases, load_compiled
sys.path.append(str(BENCH/'exact_workload'))
from additive_exact import max_saved_by_count


def get_inputs(path,site,month):
    with np.load(path/f'{site}-choices.npz') as d:
        picked=d['month']==month
        return [d[k][picked] for k in ('cents','proposal','targets','posterior')]


def search(model,center,ceiling):
    r=model.risk
    s=model.s
    value=r.absval
    prob=model.delta
    high=np.flatnonzero(center)
    high=high[np.argsort(-value[high],kind='stable')]
    cutoff=np.searchsorted(prob[high].cumsum(),model.cap)
    theta=value[high[cutoff]] if cutoff<len(high) else 0.
    loss=2*prob*np.maximum(0.,value-theta)
    slope=r.linear_risk.copy()
    for bucket in r.buckets:
        _, where=bucket.separation(center)
        if where is not None:
            slope-=bucket.cut(where)[1]
    scores=slope-loss
    upper=ceiling-1
    lower=max(model.span[0],round(ceiling*.8))
    if upper<lower:
        return None,None,0
    counts=sorted(set(np.r_[np.linspace(lower,upper,12).round().astype(int),
                            np.arange(max(lower,upper-6),upper+1)]))
    contenders={}
    best=None
    needed=np.inf
    for count in counts:
        for gamma in (0.,.025,.05,.10,.20,.35,.55,.75):
            for adjacent in (0.,.035):
                candidate=max_saved_by_count(scores-gamma*value+adjacent*s.cost*center,
                                             model.groups,count)
                net,gross,automated=model.simple_risk(candidate)
                if gross>model.gross+1e-7 or automated<model.floor-1e-7:
                    continue
                if net<=model.net+1e-7 and (best is None or candidate.sum()<best.sum()):
                    best,needed=candidate,float(net)
                contenders[candidate.tobytes()]=(float(net),candidate)
    order=sorted(contenders.values(),key=lambda x:x[0])
    for _,candidate in order[:10]:
        if best is not None and candidate.sum()>=best.sum():
            continue
        net=evaluate(model,candidate,potentials(model,candidate))
        if net<=model.net+1e-7:
            best,needed=candidate,float(net)
    return best,needed,len(order)


def main(args):
    df=pd.read_csv(args.previous/'forecast.csv')
    summary=[]
    masks={}
    with np.load(args.previous/'frozen.npz') as rost:
        for row in df.query("method=='additive' and work.notna() and lower.notna()").itertuples():
            site=row.site
            path=next((d for d in args.source if (d/f'{site}-choices.npz').exists()),None)
            if path is None:
                continue
            c,p,t,q=get_inputs(path,site,row.month)
            s=cases(c,p,t,q,load_compiled())
            model=Master(s,Risk(c,p,t,q,1.),row.cap,(row.net,8.,40.),
                         span=(0,len(c)-round(.2*len(c))) if args.open_floor else None)
            roster,bound,tried=search(model,rost[row.key],int(row.lower))
            work=None if roster is None else int(roster.sum())
            if roster is not None:
                masks[row.key]=roster
            summary.append(dict(site=site,month=row.month,cap=row.cap,control_lower=row.lower,
                                control_incumbent=row.work,eligibles=tried,review=work,
                                upper=None if roster is None else bound,key=row.key))
            print(summary[-1],flush=True)
    pd.DataFrame(summary).to_csv(args.out,index=False)
    np.savez_compressed(args.out.with_suffix('.npz'),**masks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('previous',type=Path)
    p.add_argument('source',type=Path,nargs='+')
    p.add_argument('--open-floor',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
