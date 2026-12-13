"""Bound expected net error for arbitrary correction dependence at shared marginal success."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from economic_frontier import decision_grid


def comovement_upper(auto, positive, negative, success):
    failure=1-success
    return (failure*(np.abs(auto+positive)+np.abs(auto-negative))
            +(2*success-1)*np.abs(auto))


def bounds(data, selections, metrics):
    n=len(data["cents"])
    wrong=np.flatnonzero(data["proposal"]!=data["truth"])
    amount=100*data["cents"][wrong]/np.abs(data["cents"]).sum()
    _,indices=np.unique(np.vstack((np.c_[data["company"][wrong],data["proposal"][wrong]],
                                 np.c_[data["company"][wrong],data["truth"][wrong]])),
                        axis=0,return_inverse=True)
    pos,ref=np.split(indices,2)
    width=len(np.unique(indices))
    out=[]
    for choice,rows in selections.items():
        auto=np.zeros(n,bool)
        auto[rows]=True
        residual=auto[wrong]
        signed=np.r_[amount,-amount]
        bk=np.r_[pos,ref]
        keep=np.tile(residual,2)
        base=np.bincount(bk[keep],weights=signed[keep],minlength=width)
        pos_rev=(~keep)&(signed>0)
        neg_rev=(~keep)&(signed<0)
        positive=np.bincount(bk[pos_rev],weights=signed[pos_rev],minlength=width)
        negative=np.bincount(bk[neg_rev],weights=-signed[neg_rev],minlength=width)
        for r in metrics[metrics.choice.eq(choice)].itertuples():
            cap=min(2*r.gross_pct,comovement_upper(base,positive,negative,r.p_review).sum())
            assert cap>=r.net_lower_pct-1e-10
            assert cap>=r.net_pct-5*r.mc_se_pct-1e-10
            out.append(dt(r,cap))
    return pd.DataFrame(out)


def dt(row,value):
    result=row._asdict()
    del result["Index"]
    result["dependence_upper_pct"]=value
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site-dir",type=Path,required=True)
    args=p.parse_args()
    folder=args.site_dir
    with np.load(folder/"cases.npz") as records,np.load(folder/"selection.npz") as rosters:
        data=dict(records)
        selected=dict(rosters)
    point=pd.read_csv(folder/"workload_points.csv")
    result=bounds(data,selected,point)
    result.to_csv(folder/"dependence_points.csv",index=False)
    for label,column in (("independent_moment","net_upper_pct"),
                         ("unknown_dependence","dependence_upper_pct")):
        gated=result.assign(net_pct=result[column],net_upper_pct=result[column])
        frame=decision_grid(gated,selected,(folder/"candidate.txt").read_text().strip())
        frame.to_csv(folder/f"{label}_tolerance_grid.csv",index=False)
    print(folder.name,len(result),flush=True)


if __name__=="__main__":
    main()
