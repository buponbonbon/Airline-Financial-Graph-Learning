"""Compare two exact model formulations at common monetary constraints."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd

from original_mip import Instance, Support, solve_exact
from search_joint import run
from witness_cuts import OLD, deciles


def old(path,site,month,seconds):
    with np.load(path/f"{site}-choices.npz") as data:
        pick=data["month"]==month
        c,p,t,q=[data[k][pick] for k in ("cents","proposal","targets","posterior")]
    start=monotonic()
    keep=(t!=p[:,None])&(q>0)
    ins=Instance(c,p,tuple(y[z] for y,z in zip(t,keep)),tuple(a[z] for a,z in zip(q,keep)))
    n=len(c)
    try:
        oracle=Support(ins)
        avail=seconds-(monotonic()-start)
        s=solve_exact(oracle,.9,(5.,8.,40.),(n-round(.8*n),n-round(.2*n)),
                      seconds=max(.001,avail),groups=deciles(c))
        status=("infeasible" if s.roster is None else "optimal") if s.optimal else "unresolved"
        ans=dict(site=site,month=month,n=n,status=status,seconds=monotonic()-start,
                 lower=s.lower,upper=None if s.roster is None else int(s.roster.sum()),
                 exact_aux_vars=2*oracle.states+1)
    except ArithmeticError as err:
        ans=dict(site=site,month=month,n=n,status="numerical",seconds=monotonic()-start,
                 message=str(err))
    print("previous",ans,flush=True)
    return ans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds",type=int,default=45)
    p.add_argument("--out",type=Path,default=Path("compute.csv"))
    p.add_argument("--cache",type=Path,required=True)
    args=p.parse_args()
    prior=args.cache
    prior_source=OLD.parent/"external_replay"
    results=[]
    for site in ("akaa","mynamaki"):
        for month in (1,2,3,4,5):
            a=old(prior,site,month,args.seconds)
            b=run((site,month,prior,None,prior_source,args.seconds))
            results.extend([dict(method="extended_mip",**a),dict(method="witness_master",**b)])
            pd.DataFrame(results).to_csv(args.out,index=False,float_format="%.8g")


if __name__=="__main__":
    main()
