"""Measure conditional staffing frontiers for already-defined review menus."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix


SUCCESS=(.8,.9,1.)
NET=(.25,.5,1.,2.,3.,5.,10.)
GROSS=(.5,1.,2.,4.,8.,12.)
VALUE=(25.,40.,55.)
DRAWS=768
PROFILES={"stringent":(1.,2.,40.), "moderate":(5.,8.,40.)}


def economic_metrics(data, rosters):
    cents=data["cents"]
    n=len(cents)
    den=np.abs(cents).sum()
    wrong=np.flatnonzero(data["proposal"]!=data["truth"])
    amounts=100*np.abs(cents[wrong])/den
    signs=100*cents[wrong]/den
    month1=np.c_[data["company"][wrong],data["proposal"][wrong]]
    month2=np.c_[data["company"][wrong],data["truth"][wrong]]
    _, position=np.unique(np.vstack((month1,month2)),axis=0,return_inverse=True)
    idx=np.tile(np.arange(len(wrong)),2)
    effects=coo_matrix((np.r_[signs,-signs],(position,idx))).tocsr()
    units=np.ones(len(wrong))
    error0=effects@units
    gross0=amounts.sum()
    uniforms=np.random.default_rng(272940).random((len(wrong),DRAWS),dtype=np.float32)
    correction={p:(uniforms<p).astype(float) for p in SUCCESS if p<1}
    output=[]
    for choice,automatic in rosters.items():
        coverage,policy=choice.split("__")
        mask=np.ones(n,bool)
        mask[automatic]=False
        selected=mask[wrong]
        moves=effects[:,selected]
        shift=moves@np.ones(int(selected.sum()))
        sq=moves.power(2)@np.ones(int(selected.sum()))
        value=100*np.abs(cents[automatic]).sum()/den
        reviewed_gross=amounts[selected].sum()
        for p in SUCCESS:
            net_mean=error0-p*shift
            gross=gross0-p*reviewed_gross
            lower=np.abs(net_mean).sum()
            upper=min(2*gross,np.sqrt(np.square(net_mean)+p*(1-p)*sq).sum())
            if p==1:
                net=lower
                se=0.
            else:
                draw=error0[:,None]-moves@correction[p][selected]
                realized=np.abs(draw).sum(axis=0)
                net=realized.mean()
                se=realized.std(ddof=1)/np.sqrt(DRAWS)
                assert lower-5*se-1e-10<=net<=upper+5*se+1e-10
                assert abs(draw.sum(axis=0)).max() <=1e-8
            assert upper>=lower-1e-10
            output.append(dict(choice=choice,policy=policy,coverage=float(coverage),p_review=p,
                               n=n,reviews=int(mask.sum()),gross_pct=gross,net_pct=net,
                               mc_se_pct=se,net_lower_pct=lower,
                               net_upper_pct=upper,auto_value_pct=value,
                               hours_uniform_2m=float(mask.sum()/30)))
    return pd.DataFrame(output)


def select(points, limits):
    net,gross,value=limits
    return points.loc[points.net_pct.le(net)&points.gross_pct.le(gross)&points.auto_value_pct.ge(value)].sort_values(
        ["reviews","net_pct","gross_pct","policy","coverage"]).head(1)


def workload(n, control, candidate):
    # Exclusive counts for the review sets equal the opposite automatic-set difference.
    candidate_only=int(np.setdiff1d(control,candidate,assume_unique=True).size)
    control_only=int(np.setdiff1d(candidate,control,assume_unique=True).size)
    assert candidate_only-control_only==(n-len(candidate))-(n-len(control))
    a,b=candidate_only,control_only
    return dict(candidate_only=a,control_only=b,
                min_delta_at_r2=a-2*b,max_delta_at_r2=2*a-b,
                candidate_robust_r2=(2*a<b),control_robust_r2=(a>2*b),
                candidate_tolerance=b/a if a else None,
                control_tolerance=a/b if b else None)


def decision_grid(metrics, rosters, candidate):
    settings=list(product(NET,GROSS,VALUE))
    output=[]
    for rate,post in metrics.groupby("p_review"):
        for net,gross,value in settings:
            limits=(net,gross,value)
            detail=dict(p_review=rate,net_limit=net,gross_limit=gross,auto_value_floor=value,
                        profile=next((k for k,v in PROFILES.items() if v==limits),""))
            controls=post[post.policy.ne(candidate)]
            candidates=post[post.policy.eq(candidate)]
            rows={}
            for group,table in (("control",controls),("candidate",candidates)):
                best=select(table,limits)
                detail[group+"_feasible"]=bool(len(best))
                if len(best):
                    r=best.iloc[0]
                    rows[group]=r
                    for key in ("choice","reviews","hours_uniform_2m","net_pct","net_upper_pct",
                                "gross_pct","auto_value_pct"):
                        detail[f"{group}_{key}"]=r[key]
                    detail[group+"_bound_feasible"]=bool(r.net_upper_pct<=net)
            if len(rows)==2:
                c,a=rows["control"],rows["candidate"]
                detail["review_delta"]=int(a.reviews-c.reviews)
                detail["candidate_to_control_mean_time_break_even"]=float(c.reviews/a.reviews)
                detail.update(workload(int(c.n),rosters[c.choice],rosters[a.choice]))
            output.append(detail)
    return pd.DataFrame(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site-dir",required=True,type=Path)
    args=p.parse_args()
    folder=args.site_dir
    with np.load(folder/"cases.npz") as records,np.load(folder/"selection.npz") as selections:
        data=dict(records)
        rosters=dict(selections)
    metrics=economic_metrics(data,rosters)
    cand=(folder/"candidate.txt").read_text().strip()
    grid=decision_grid(metrics,rosters,cand)
    metrics.to_csv(folder/"workload_points.csv",index=False)
    grid.to_csv(folder/"tolerance_grid.csv",index=False)
    print(folder.name,len(metrics),len(grid),flush=True)


if __name__=="__main__":
    main()
