"""Construct rosters before reading references, then compare locked metrics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from quantile_review import Risk, TOL, deciles, menu_ranking, solve

PROFILES = [(0.9,5), (0.9,10), (1.,5), (1.,10)]


def options(risk, cuts, groups, caps):
    idx = [i for i in range(len(cuts["wide"])) if cuts["wide"][i][0] in cuts["coarse"]]
    chosen = {}
    for label, menus in cuts["menus"].items():
        metrics = np.array([risk.metrics(s) for s in menus])
        for mode, pool in [("fine",np.arange(len(metrics))),("coarse",idx)]:
            a = metrics[pool]
            feasible = (a[:,0]<=caps[0]+TOL) & (a[:,1]<=caps[1]+TOL) & (a[:,2]>=caps[2]-TOL)
            if np.any(feasible):
                pick = np.flatnonzero(feasible)[0]
                chosen[f"{label}_{mode}"] = menus[pool[pick]]
            else:
                chosen[f"{label}_{mode}"] = None
    return chosen


def measure(method, roster, risk, details=None):
    fields = dict(method=method, reviews=None, valid_proxy=None, net_pred=None,gross_pred=None,value=None)
    if roster is not None:
        fields.update(dict(zip(("net_pred","gross_pred","value"),risk.metrics(roster))))
        fields["reviews"]=int(roster.sum())
    if details:
        fields.update({k:v for k,v in asdict(details).items() if k!="review"})
    return fields


def thresholds(cents,score):
    quantiles = deciles(cents)
    n = len(cents)
    fine = np.unique(np.rint(n*np.arange(20,81)/100).astype(int))[::-1]
    coarse = set(np.rint(n*np.arange(20,81,10)/100).astype(int))
    rankings = {"confidence":score, "money": -np.abs(cents)*(1-score)}
    menus = {label:list(menu_ranking(s,quantiles,fine)) for label,s in rankings.items()}
    span = (n-int(fine[0]), n-int(fine[-1]))
    return quantiles,span,{"menus":menus,"wide":[(k, n-k) for k in fine], "coarse":coarse}


def run_batch(args):
    cache,site,month,limit,origin,profiles = args
    sys.path.insert(0,origin)
    import replay
    with np.load(cache/f"{site}-choices.npz") as f:
        row = f["month"]==month
        cents,proposal,targets,prob = (f[key][row] for key in ("cents","proposal","targets","posterior"))
    n = len(cents)
    groups,span,cuts = thresholds(cents,np.sum(prob*(targets==proposal[:,None]),axis=1))
    entries = []
    cached_risks = {}
    for success,net in profiles:
        if success not in cached_risks:
            cached_risks[success] = Risk(cents,proposal,targets,prob,success)
        risk = cached_risks[success]
        caps = (net,8.,40.)
        menus = options(risk,cuts,groups,caps)
        active = [r for r in menus.values() if r is not None]
        anchor = min(active,key=lambda r:(r.sum(),*risk.metrics(r)[:2]),default=None)
        gross = solve(risk,groups,caps,span,seconds=limit,use_gross=True)
        if gross.review is not None and (anchor is None or gross.review.sum() < anchor.sum()):
            anchor = gross.review
        if not risk.buckets:
            joint = gross
        else:
            joint = solve(risk,groups,caps,span,seconds=limit,incumbent=anchor)
        for method,roster in menus.items():
            entries.append((success,net,risk,measure(method,roster,risk),roster))
        for method,info in [("gross_exact",gross),("joint",joint)]:
            entries.append((success,net,risk,measure(method,info.review,risk,info),info.review))
        if active:
            base = min(active,key=lambda r:(r.sum(),*risk.metrics(r)[:2]))
            k = int(base.sum())
            e,g,v = risk.metrics(base)
            bound = (max(40.,v-.5),v+.5)
            fixed = solve(risk,groups,caps,(k,k),seconds=limit,incumbent=base,fixed_band=bound)
            entries.append((success,net,risk,measure("fixed_budget_value",fixed.review,risk,fixed),fixed.review))

    # HOLDOUT LABEL BARRIER. Above, only the choice file is accessed.
    known = np.load(cache/f"{site}-evaluation.npy")[row]
    result = []
    hindsight = {}
    for success,net,risk,stats,roster in entries:
        if (success,net) not in hindsight:
            caps = (net,8.,40.)
            realized = Risk(cents,proposal,known[:,None],np.ones((n,1)),success)
            info = solve(realized,groups,caps,span,seconds=limit)
            optimistic = measure("hindsight",info.review,realized,info)
            hindsight[success,net] = (optimistic,info.review)
        measured = dict(net_eval=None,gross_eval=None,valid_proxy=None)
        if roster is not None:
            observed = replay.cash_metrics(cents,proposal,known,~roster,success)
            measured.update(net_eval=observed[0],gross_eval=observed[1],
                            valid_proxy=bool(replay.passes(observed,net,8.,40.)))
        result.append(dict(site=site,month=month,n=n,success=success,net_cap=net,
                           interaction_buckets=len(risk.buckets),all_buckets=risk.all_buckets,
                           **(stats|measured)))
    for (success,net),(stats,roster) in hindsight.items():
        stats["net_eval"] = stats.pop("net_pred")
        stats["gross_eval"] = stats.pop("gross_pred")
        stats["valid_proxy"] = None if roster is None else True
        result.append(dict(site=site,month=month,n=n,success=success,net_cap=net,**stats))
    print(site,month,[(r["net_cap"],r["success"],r["method"],r["reviews"],r["valid_proxy"]) for r in result
                            if r["method"] in {"joint","hindsight"}],flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=16.0)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--months",nargs="+",type=int,default=[10,11,12])
    p.add_argument("--primary-only",action="store_true")
    args=p.parse_args()
    profiles=PROFILES[:1] if args.primary_only else PROFILES
    sites=sorted(path.name.removesuffix("-choices.npz") for path in args.cache.glob("*-choices.npz"))
    jobs=[(args.cache,s,m,args.seconds,str(args.source.resolve()),profiles)
          for m in args.months for s in sites]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=[x for batch in pool.map(run_batch,jobs) for x in batch]
    pd.DataFrame.from_records(records).to_csv(args.out,index=False,float_format="%.8g")


if __name__=='__main__':
    main()
