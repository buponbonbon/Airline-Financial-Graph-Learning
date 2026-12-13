"""Give gross baselines the benefit of any nearly tied second-round roster."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

import adaptive


def cheaper_risk_on_ties(close, references, policy, share, seed, seconds):
    budget=round(share*len(references))
    quotas=adaptive.quotas(close.strata,budget)
    initial=close.stage_one(policy,quotas,budget)
    revealed=initial&(np.random.default_rng(seed).random(len(references))<.9)
    evidence=np.full(len(references),-100_000,dtype=int)
    evidence[revealed]=references[revealed]
    posterior=close.posterior(revealed,evidence)
    proposed=close.target[np.arange(len(references)),posterior.argmax(axis=1)]
    proposed[revealed]=evidence[revealed]
    score=100*close.amount*(1-posterior.max(axis=1))/close.amount.sum()
    centered=100*close.amount/close.amount.sum()
    incumbent,status=adaptive.finish(score,centered,close.strata,initial,quotas)
    if status!='optimal':
        return dict(status='baseline_optimum_unresolved')
    n=len(references)
    periods,location=np.unique(np.r_[proposed,references],return_inverse=True)
    a,b=np.split(location,2)
    width=len(periods)
    seq=np.arange(n)
    flows=np.zeros((width,n))
    weight=100*close.cents.astype(float)/close.amount.sum()
    flows[a,seq]+=weight
    flows[b,seq]-=weight
    # Relax to the expected signed net loss. This is a lower bound on
    # the worst expected absolute net loss among the tied choices.
    rows=[np.r_[score,np.zeros(width)],np.r_[centered,np.zeros(width)]]
    lo=[float(score@incumbent)-1e-5,-np.inf]
    hi=[np.inf,60.-float(centered@initial)]
    for g,q in zip(close.strata,quotas):
        rule=np.zeros(n+width)
        rule[g]=1.
        rows.append(rule)
        lo.append(q-initial[g].sum())
        hi.append(q-initial[g].sum())
    for period,v in enumerate(flows):
        for s in (-1,1):
            row=np.r_[s*.9*v,np.zeros(width)]
            row[n+period]=-1.
            rows.append(row)
            lo.append(-np.inf)
            hi.append(s*v.sum())
    obj=np.r_[np.zeros(n),np.ones(width)]
    integer=np.r_[np.ones(n),np.zeros(width)]
    constraints=LinearConstraint(csr_matrix(rows),lo,hi)
    box=Bounds(0.,np.r_[~initial,np.full(width,np.inf)])
    solution=milp(obj,integrality=integer,bounds=box,constraints=constraints,
                  options={'time_limit':seconds,'mip_rel_gap':0.})
    lower=getattr(solution,'mip_dual_bound',None)
    if lower is not None and np.isfinite(lower):
        return dict(status='optimal' if solution.success else 'bounded',lower_net=lower,
                    proves_no_tied_qualification=bool(lower>5.+1e-6))
    return dict(status='no_dual_bound')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('prepared'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--only')
    p.add_argument('--file',default='tie-check.csv')
    a=p.parse_args()
    adaptive.MIP_SECONDS=20.
    rows=[]
    cases=[('mynamaki',2,.5),('kuopio',6,.2),('sipoo',11,.2),('valkeakoski',11,.2)]
    for site,month,share in cases:
        if a.only and site!=a.only:
            continue
        model=pd.read_csv(a.out/f'{site}-latent-model.csv').iloc[0]
        args=adaptive.load(None,a.inputs/'eval',site)
        use=args[0]%12+1==month
        close=adaptive.Close(*(col[use] for col in args[:3]),adaptive.normalized(args[3][use]),
                             (model.rho,model.strength))
        truth=np.load(a.inputs/'eval'/f'{site}-truth.npy')[use]
        for variant in ('static_gross','adaptive_gross'):
            for seed in adaptive.SEEDS if variant=='adaptive_gross' else adaptive.SEEDS[:1]:
                stats=cheaper_risk_on_ties(close,truth,variant,share,seed,8.)
                row=dict(site=site,month=month,review_share=share,mode=variant,seed=seed,**stats)
                rows.append(row)
                print(row,flush=True)
                pd.DataFrame(rows).to_csv(a.out/a.file,index=False)


if __name__=='__main__':
    main()
