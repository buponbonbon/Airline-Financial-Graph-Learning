"""Bound the minimum full-network workload with exact additive and sign-law cuts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd

from witness_cuts import Problem, Risk, deciles, make_cut, solve_lower, OLD
from quantile_review import solve, menu_ranking, Solution


def run(job):
    site,month,path,reference_csv,source,seconds,*settings=job
    maximum_auto=settings[0] if settings else .8
    sys.path.insert(0,str(source))
    import replay
    with np.load(path/f"{site}-choices.npz") as data:
        pick=data["month"]==month
        x=[data[k][pick] for k in ("cents","proposal","targets","posterior")]
    start=monotonic()
    p=.9
    n=len(x[0])
    risk=Risk(*x,p)
    full=Problem(*x)
    if reference_csv:
        row0=pd.read_csv(reference_csv).query("site == @site and month == @month").set_index("choice")
        initial_signature=row0.loc["all_auto","verdict"]
    else:
        initial_signature=full.check(np.ones(n),seconds=3.,core_size=6).verdict
    span=(n-round(maximum_auto*n),n-round(.2*n))
    groups=deciles(x[0])
    caps=(5.,8.,40.)
    # Find inexpensive feasible additive incumbents before solving. In particular,
    # a passing ranking roster at the imposed minimum is a mathematical optimum.
    confidence=np.sum(x[3]*(x[2]==x[1][:,None]),axis=1)
    scoring=(confidence,-np.abs(x[0])*(1-confidence))
    levels=np.unique([np.rint(n*share/100) for share in range(20,int(round(100*maximum_auto))+1)])[::-1].astype(int)
    seed=None
    for left,right in zip(*(menu_ranking(score,groups,levels) for score in scoring)):
        candidates=[s for s in (left,right) if
                    risk.gross @ (1-p*s) <= min(caps[1],caps[0]/2)+1e-8 and risk.absval@(1-s)>=caps[2]-1e-8]
        if candidates:
            seed=candidates[0]
            break
    if maximum_auto > .8:
        from additive_exact import find_additive
        exact_count, exact_roster = find_additive(risk, groups, caps, (span[0], min(span[1], 450)))
    else:
        exact_count, exact_roster = None, None
    if exact_roster is not None:
        add=Solution(exact_roster,exact_count,True,"optimal",0,0.)
    elif seed is not None and seed.sum()==span[0]:
        add=Solution(seed,int(seed.sum()),True,"optimal",0,0.)
    else:
        add=solve(risk,groups,caps,span,use_gross=True,seconds=min(9,seconds/6),incumbent=seed)
    best=add.review
    baseline=None if best is None else int(best.sum())
    if add.review is not None and add.review.sum()==span[0]:
        label="exact_optimum"
        lower=span[0]
        count=0
    elif initial_signature=="attained":
        # If one law attains 2G before review, independent thinning of the
        # within-case activity gives equality for EVERY roster.
        label="all_rosters_additive"
        lower=add.minimum
        count=0
    else:
        from sign_law import gross_roster
        focus,_=gross_roster(risk,x[0],seconds=6.)
        cuts=[]
        if focus is not None:
            for core in (6,8,10):
                if full.check(1-p*focus,seconds=4.,core_size=core).verdict=="attained":
                    cuts.append(make_cut(full,x[0],full.witness,p))
                    break
        label="unresolved"
        lower=span[0]
        count=0
        pricing=None
        master_seconds = 10. if seconds <= 150. else min(65., seconds/3)
        for step in range(40):
            left=seconds-(monotonic()-start)
            if left<.5:
                break
            max_count=None if best is None else int(best.sum())-1
            candidate,bd,code=solve_lower(x[0],risk,full,cuts,max_count=max_count,seconds=min(master_seconds,left),initial_span=span)
            if code=="infeasible":
                label="exact_optimum" if best is not None else "exact_infeasible"
                lower=None if best is None else int(best.sum())
                break
            lower=max(lower,bd)
            if candidate is None:
                break
            e,g,v=risk.metrics(candidate)
            if e<=caps[0]+1e-8 and g<=caps[1]+1e-8 and v>=caps[2]-1e-8:
                best=candidate
                if candidate.sum()<=lower:
                    label="exact_optimum"
                    lower=int(candidate.sum())
                    break
                continue
            found=False
            for core in (6,8,10):
                trial=full.check(1-p*candidate,seconds=min(3.,max(.5,left/5)),core_size=core)
                if trial.verdict=="attained":
                    cut=make_cut(full,x[0],full.witness,p)
                    if cut.value(candidate)>caps[0]+1e-7:
                        cuts.append(cut)
                        count+=1
                        found=True
                    break
            if not found:
                if pricing is None:
                    from sign_pricing import Pricing
                    pricing=Pricing(full,x[0],p,max_alternatives=4)
                can=pricing.evaluate(candidate,seconds=max(.5,min(16.,seconds-(monotonic()-start))))
                if can.upper<=caps[0]+1e-8 and g<=caps[1]+1e-8 and v>=caps[2]-1e-8:
                    best=candidate
                    if candidate.sum()<=lower:
                        label="exact_optimum"
                        lower=int(candidate.sum())
                        break
                    continue
                if can.lower>caps[0]+1e-7 and can.gamma is not None:
                    cut=make_cut(full,x[0],can.gamma,p,top=4)
                    if cut.value(candidate)>caps[0]+1e-7:
                        cuts.append(cut)
                        count+=1
                        continue
                label="joint_risk_unresolved"
                break
    nreview=None if best is None else int(best.sum())
    record=dict(site=site,month=month,n=n,additive=baseline,lower=lower,upper=nreview,
                status=label,additive_status=add.status,additive_lower=add.minimum,new_cuts=count,seconds=monotonic()-start,qualified=None)
    if best is not None:
        # Outcome labels only used for the prechosen roster.
        truth=np.load(path/f"{site}-evaluation.npy")[pick]
        realized=replay.cash_metrics(x[0],x[1],truth,~best,p)
        record.update(net_eval=realized[0],gross_eval=realized[1],value=realized[2],
                      qualified=bool(replay.passes(realized,*caps)))
    print(record,flush=True)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=OLD/"2026-cached/vendor")
    p.add_argument("--source",type=Path,default=OLD.parent/"external_replay")
    p.add_argument("--reference",type=Path,default=Path(__file__).resolve().parent/"results/frozen-neighborhoods.csv")
    p.add_argument("--out",type=Path,default=Path("joint_bounds.csv"))
    p.add_argument("--seconds",type=float,default=60.)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--external",action="store_true")
    p.add_argument("--max-auto",type=float,default=.8)
    p.add_argument("--months",type=int,nargs="+",default=list(range(1,6)))
    args=p.parse_args()
    sites=[f.name.removesuffix("-choices.npz") for f in sorted(args.cache.glob("*-choices.npz"))]
    reference=None if args.external else args.reference
    jobs=[(s,m,args.cache,reference,args.source,args.seconds,args.max_auto) for s in sites for m in args.months]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=list(pool.map(run,jobs))
    pd.DataFrame(records).to_csv(args.out,index=False,float_format="%.8g")
