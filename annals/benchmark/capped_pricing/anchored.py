"""Workload search from valid affine potentials and exact capped pricing."""
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.optimize import Bounds,milp

from pricing import Result, Rows


def signed_bucket_duals(risk,roster):
    """Find each one-period optimal potential by balancing two capacity fills."""
    result={}
    for period,bucket in risk.by_period.items():
        useful=~roster[bucket.idx]
        x=np.zeros(len(bucket.idx))
        picks=[]
        for positive in (True,False):
            idx=np.flatnonzero(useful&(bucket.positive==positive))
            idx=idx[np.argsort(-bucket.q[idx],kind='stable')]
            capacities=2*bucket.weight[idx]
            fill=np.r_[0.,capacities.cumsum()]
            cost=np.r_[0.,(capacities*bucket.q[idx]).cumsum()]
            picks.append((idx,capacities,fill,cost))
        cut=np.unique(np.concatenate([fill for _,_,fill,_ in picks]))
        benefit=sum(np.interp(cut,fill,cost) for _,_,fill,cost in picks)
        common=cut[np.argmin(cut-benefit)]
        for idx,capacity,fill,_ in picks:
            x[idx]=np.minimum(capacity,np.maximum(0.,common-fill[:-1]))
        result[int(period)]=(bucket.idx,bucket.weight-x)
    return result


def potentials(model,anchor):
    """Dual prices for automation and for review, both in amount units."""
    s=model.s
    risk=model.risk
    autoprice=s.lipschitz.copy()
    values=s.data.buckets
    for b,(idx,coeff) in signed_bucket_duals(risk,anchor).items():
        change=np.zeros(s.n)
        change[idx]=coeff-s.weights[idx]
        bidx=np.searchsorted(values,b)
        mask=(s.source==bidx)|(s.destination==bidx)
        autoprice[mask]+=change[s.case[mask]]
    indices=np.flatnonzero(anchor)
    by_amount=indices[np.argsort(-s.weights[indices],kind='stable')]
    mass=model.delta[by_amount].cumsum()
    kidx=np.searchsorted(mass,model.cap,side='left')
    theta=2*s.weights[by_amount[kidx]] if kidx<len(by_amount) else 0.
    reviewprice=np.maximum(s.lipschitz-theta,0.)
    return autoprice,reviewprice


def evaluate(model,roster,duals):
    a,b=duals
    lookup=model.s.case
    price=np.where(roster[lookup],b,a)
    *_,score=model.s.separate_capped(price,roster,model.cap)
    return float(model.s.q@price+score)


@dataclass
class Search:
    result: Result
    initial_bound: float
    issued_bound: float | None


def search(model,anchor,seconds,max_rounds=35):
    """Solve the restricted-certificate problem for a frozen pair of price tables."""
    clock=monotonic()
    a,b=potentials(model,anchor)
    old,_,_=model.simple_risk(anchor)
    first=evaluate(model,anchor,(a,b))
    if first>old+2e-6:
        # Use the better independent additive start if 2G is already tighter.
        if np.isclose(old,2*model.simple_risk(anchor)[1],atol=1e-8):
            a=model.s.lipschitz.copy()
            first=evaluate(model,anchor,(a,b))
        if first>old+2e-6:
            raise ArithmeticError((first,old))
    s=model.s
    n=model.n
    change=b-a
    objective=np.r_[np.ones(n),np.zeros(2+n)]
    indices=np.arange(n)
    eta=n
    theta=n+1
    slack=n+2+np.arange(n)
    rows=Rows(len(objective))
    rows.add(indices,np.ones(n),*model.span)
    rows.add(indices,s.weights,high=100.-model.floor)
    for group in model.groups:
        d=np.full(n,-len(group)/n)
        d[group]+=1.
        rows.add(indices,d,-1.,1.)
    for i,j in enumerate(slack):
        if model.delta[i]>0:
            rows.add([i,theta,j],[s.cost[i],-model.delta[i],-1.],high=0.)
    rows.add(np.r_[indices,theta,slack],np.r_[-s.cost,model.cap,np.ones(n)],
             high=model.gross-s.cost.sum())
    marg_slope=np.bincount(s.case,weights=s.q*change,minlength=n)
    rows.add(np.r_[indices,eta],np.r_[marg_slope,1.],high=model.net-s.q@a)
    limits=Bounds(0.,np.r_[np.ones(n),np.full(n+2,np.inf)])
    seen=set()
    __,g,v=model.simple_risk(anchor)
    initial_ok=first<=model.net+1e-8 and g<=model.gross+1e-8 and v>=model.floor-1e-8
    best=anchor if initial_ok else None
    bound=first if initial_ok else None
    for k in range(1,max_rounds+1):
        left=seconds-(monotonic()-clock)
        if left<.01:
            break
        if best is not None:
            if best.sum()==model.span[0]:
                break
            rows.high[0]=int(best.sum())-1
        fit=milp(objective,integrality=objective,bounds=limits,constraints=rows.constraint(),
                 options={'mip_rel_gap':0.,'time_limit':left})
        if fit.x is None:
            break
        r=fit.x[:n]>.5
        price=np.where(r[s.case],b,a)
        states,coeff,failed,score=s.separate_capped(price,r,model.cap)
        valid=s.q@price+score
        gross=model.simple_risk(r)[1]
        value=model.simple_risk(r)[2]
        if valid<=model.net+1e-7 and gross<=model.gross+1e-7 and value>=model.floor-1e-7:
            best,bound=r,float(valid)
            continue
        key=(tuple(states),coeff.tobytes(),failed.tobytes())
        if key in seen:
            break
        seen.add(key)
        slope=np.bincount(s.case[states],weights=-change[states],minlength=n)
        slope[~failed]-=coeff[~failed]
        rows.add(np.r_[indices,eta],np.r_[slope,-1.],high=a[states].sum()-coeff.sum())
    return Search(Result(None,best,bound,'anchored' if best is not None else 'unresolved',k),first,bound)
