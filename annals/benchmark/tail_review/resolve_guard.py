"""Independently close reported guard bounds using an explicit top-k epigraph."""

import argparse

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from panel_inputs import arguments, panel as sources

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from guarded import Oracle, deciles, optimize


def gross_epigraph(oracle,groups,k,seconds):
    n=len(oracle.gross)
    ids=oracle.wrong
    m=len(ids)
    width=n+m+1
    theta=n
    first=n+1
    rows=[]
    low=[]
    high=[]

    def row(columns,coefficients,lo=-np.inf,hi=np.inf):
        rows.append((np.asarray(columns),np.asarray(coefficients)))
        low.append(lo)
        high.append(hi)

    span=n-round(.8*n),n-round(.2*n)
    ix=np.arange(n)
    row(ix,np.ones(n),*span)
    row(ix,oracle.weight,hi=60.)
    for g in groups:
        coeff=np.full(n,-len(g)/n)
        coeff[g]+=1.
        row(ix,coeff,-1.,1.)
    for j,i in enumerate(ids):
        row([i,theta,first+j],[oracle.gross[i],-1.,-1.],hi=0.)
    row(np.r_[ids,theta,first+np.arange(m)],
        np.r_[-oracle.gross[ids],k,np.ones(m)],hi=2.5-oracle.gross.sum())
    rr=np.repeat(np.arange(len(rows)),[len(x[0]) for x in rows])
    cc=np.concatenate([x[0] for x in rows])
    values=np.concatenate([x[1] for x in rows])
    A=coo_matrix((values,(rr,cc)),shape=(len(rows),width)).tocsr()
    levels=LinearConstraint(A,low,high)
    bounds=Bounds(0.,np.r_[np.ones(n),np.full(m+1,np.inf)])
    vector=np.r_[np.ones(n),np.zeros(m+1)]
    control=np.r_[np.ones(n),np.zeros(m+1)]
    settings={'time_limit':seconds,'mip_rel_gap':0.}
    # Linear relaxation infeasibility is already a complete certificate.
    relaxed=milp(vector,bounds=bounds,constraints=levels,options={'time_limit':8.})
    if relaxed.status==2:
        return None,None,'infeasible_lp',None
    solved=milp(vector,integrality=control,bounds=bounds,constraints=levels,options=settings)
    if solved.status==2:
        return None,None,'infeasible',None
    lower=span[0]
    if relaxed.fun is not None and relaxed.success:
        lower=max(lower,int(np.ceil(relaxed.fun-1e-7)))
    dual=getattr(solved,'mip_dual_bound',None)
    if dual is not None and np.isfinite(dual):
        lower=max(lower,int(np.ceil(dual-1e-7)))
    r=solved.x[:n]>.5 if solved.x is not None else None
    upper=None
    if r is not None and oracle.gross_cut(r,k)[0]<=2.5+1e-7:
        upper=int(r.sum())
    status='optimal' if upper is not None and upper==lower else 'unresolved'
    return lower,upper,status,r if upper is not None else None


def call(job):
    directory,site,month,k,model=job
    with np.load(directory/f'{site}-choices.npz') as d:
        use=d['month']==month
        c,p=(d[x][use] for x in ('cents','proposal'))
    truth=np.load(directory/f'{site}-evaluation.npy')[use]
    oracle=Oracle(c,p,truth)
    groups=deciles(c)
    if model=='additive':
        lower,upper,status,_=gross_epigraph(oracle,groups,k,85.)
    else:
        n=len(c)
        sizes=sorted(set(n-round(n*r) for r in np.linspace(.20,.80,13)),reverse=True)
        lower,upper,status,_=optimize(oracle,sizes,groups,k,False,seconds=75.)
    row=dict(site=site,month=month,failure_budget=k,model=model,lower=lower,upper=upper,status=status)
    print(row,flush=True)
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument('--initial',default=Path('guarded.csv'),type=Path)
    parser.add_argument('--out',default=Path('guarded-resolution.csv'),type=Path)
    parser.add_argument('--warm-kuopio-june',action='store_true')
    opts=parser.parse_args()
    spec=sources(opts)
    if opts.warm_kuopio_june:
        directory=spec['kuopio'][0]
        with np.load(directory/'kuopio-choices.npz') as data:
            use=data['month']==6
            cents,proposal=[data[name][use] for name in ('cents','proposal')]
        truth=np.load(directory/'kuopio-evaluation.npy')[use]
        oracle=Oracle(cents,proposal,truth)
        groups=deciles(cents)
        lo,hi,status,roster=gross_epigraph(oracle,groups,3,85.)
        n=len(cents)
        sizes=sorted(set(n-round(n*y) for y in np.linspace(.2,.8,13)),reverse=True)
        signed=optimize(oracle,sizes,groups,3,False,seconds=140.,incumbent=roster)
        print('Additive lower/upper/status:',(lo,hi,status),'Signed:',signed)
        raise SystemExit(0)
    initial=pd.read_csv(opts.initial)
    jobs=[(spec[r.site][0],r.site,r.month,r.failure_budget,r.model)
          for r in initial[initial.status.eq('unresolved')].itertuples()]
    rows=[]
    with ProcessPoolExecutor(1) as pool:
        for row in pool.map(call,jobs):
            rows.append(row)
            pd.DataFrame(rows).to_csv(opts.out,index=False)
