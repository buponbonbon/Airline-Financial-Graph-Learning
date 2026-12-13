"""Exact finite-sign roster optimization and certified calendar projection."""

from dataclasses import dataclass
from itertools import product
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class Rows:
    def __init__(self):
        self.row, self.col, self.val, self.rhs = [], [], [], []
        self.total = 0

    def add(self, columns, values, rhs):
        limit = np.atleast_1d(rhs).astype(float)
        ids = np.arange(self.total,self.total+len(limit),dtype=np.int32)
        self.total += len(limit)
        self.rhs.append(limit)
        for field, weight in zip(columns, values, strict=True):
            a,b = np.asarray(field,dtype=np.int32),np.asarray(weight,dtype=float)
            if len(ids)==1:
                a,b=np.broadcast_arrays(a,b)
                ix=np.full(a.size,ids[0],dtype=np.int32)
            else:
                a,b=np.broadcast_arrays(a,b,ids)[:2]
                ix=ids
            self.row.append(ix)
            self.col.append(a.ravel())
            self.val.append(b.ravel())

    def matrix(self,n):
        mat=coo_matrix((np.concatenate(self.val),(np.concatenate(self.row),
                        np.concatenate(self.col))),shape=(self.total,n)).tocsr()
        return LinearConstraint(mat,-np.inf,np.concatenate(self.rhs))


def fractional_tail(w,p,k):
    order=np.argsort(-w,kind='stable')
    mass=p[order]
    used=np.minimum(mass,np.maximum(0.,k-np.r_[0.,mass.cumsum()[:-1]])) if len(order) else mass
    return float(w[order]@used)


def projection(c,p,t,q,b):
    available=np.unique(np.r_[p,t[q>0.]])
    w=100*np.abs(c)/np.abs(c).sum()
    importance=np.array([w@(q*(t==s)).sum(axis=1) for s in available])
    chosen=np.unique(np.r_[p,available[np.argsort(-importance,kind='stable')[:b]]])
    remove=~np.isin(t,chosen)
    tail=(q*remove).sum(axis=1)
    out_t=np.where(remove,p[:,None],t)
    return out_t,tail,chosen


@dataclass
class Result:
    status: str
    lower: int | None
    roster: np.ndarray | None
    net: float | None
    gross: float | None
    value: float | None
    seconds: float
    signs: int
    rows: int


def solve(c,p,t,q,original_t,tail,cap,mode,seconds=15.,fixed=None,
          thresholds=(5.,8.,40.),span=None,presolve=True):
    """Use full-support gross. Necessary or sufficient net uses a projection."""
    start=monotonic()
    n=len(c)
    net_limit,gross_limit,value_floor=thresholds
    signs_used=np.unique(np.r_[p,t[q>0.]])
    S=2**len(signs_used)
    u=np.searchsorted(signs_used,p)
    i,j=np.nonzero((t!=p[:,None])&(q>0.))
    targets=np.searchsorted(signs_used,t[i,j])
    probabilities=q[i,j]
    w=100*np.abs(c)/np.abs(c).sum()
    signed=w*np.sign(c)
    gross_mass=(q*(p[:,None]!=original_t)).sum(axis=1)
    gross_cost=w*gross_mass
    tail_cost=w*tail
    default_span=(n-round(.8*n),n-round(.2*n))
    span=span or default_span
    idx=np.arange(n)
    counter=n

    def allocate(size):
        nonlocal counter
        fields=np.arange(counter,counter+size)
        counter += size
        return fields

    lam=allocate(len(i))
    theta,=allocate(1)
    gs=allocate(n).astype(int)
    eta,=allocate(1)
    if mode=='upper' and tail.any():
        delta,=allocate(1)
        ts=allocate(n)
    else:
        delta,ts=None,np.array([],dtype=int)
    signs=np.asarray(list(product((-1.,1.),repeat=len(signs_used))))
    gamma=allocate(S*n).reshape(S,n)
    z=allocate(S)
    rows=Rows()
    if span is not None:
        rows.add((idx,),(np.ones(n),),span[1])
        rows.add((idx,),(-np.ones(n),),-span[0])
    rows.add((idx,),(w,),100.-value_floor)
    for part in np.array_split(np.argsort(w,kind='stable'),10):
        coef=np.full(n,-len(part)/n)
        coef[part]+=1.
        rows.add((idx,),(coef,),1.)
        rows.add((idx,),(-coef,),1.)
    rows.add((idx,theta,gs),(gross_cost,-gross_mass,-1.),np.zeros(n))
    rows.add((idx,theta,gs),(-gross_cost,cap,np.ones(n)),gross_limit-gross_cost.sum())
    if delta is not None:
        rows.add((idx,delta,ts),(tail_cost,-tail,-1.),np.zeros(n))
        rows.add((lam,eta,idx,delta,ts),(probabilities,1.,-2.*tail_cost,2.*cap,2.),
                 net_limit-2.*tail_cost.sum())
    else:
        limit=net_limit+2.*tail_cost.sum() if mode=='lower' else net_limit
        rows.add((lam,eta),(probabilities,1.),limit)
    for s in range(S):
        d=(signs[s,u[i]]-signs[s,targets])*signed[i]
        rows.add((gamma[s,i],lam,i),(-1.,-1.,-d),-d)
        use=d>0.
        if use.any():
            rows.add((gamma[s,i[use]],lam[use],z[s]),(-1.,-1.,-1.),-d[use])
        rows.add((gamma[s],z[s],eta),(1.,cap,-1.),0.)
    lower=np.zeros(counter)
    upper=np.full(counter,np.inf)
    upper[:n]=1.
    lower[lam]=-2.*w[i]
    upper[lam]=2.*w[i]
    objective=np.zeros(counter)
    objective[:n]=1.
    if mode=='risk':
        objective[:n]=0.
        objective[lam]=probabilities
        objective[eta]=1.
    flags=np.zeros(counter)
    if fixed is not None:
        lower[:n]=upper[:n]=fixed.astype(float)
    else:
        flags[:n]=1.
    matrix=rows.matrix(counter)
    fit=milp(objective,integrality=flags,bounds=Bounds(lower,upper),constraints=matrix,
             options={'time_limit':seconds,'mip_rel_gap':0.,'presolve':presolve})
    elapsed=monotonic()-start
    if fit.status==2:
        return Result('infeasible',None,None,None,None,None,elapsed,S,rows.total)
    lower_bound=span[0]
    dual=getattr(fit,'mip_dual_bound',None)
    if dual is not None and np.isfinite(dual) and mode!='risk':
        lower_bound=max(lower_bound,int(np.ceil(dual-1e-6)))
    if fit.x is None:
        return Result('bounded',lower_bound,None,None,None,None,elapsed,S,rows.total)
    r=fit.x[:n]>.5
    net=float(fit.x[eta]+probabilities@fit.x[lam])
    if mode=='upper':
        net+=2.*(tail_cost[~r].sum()+fractional_tail(w[r],tail[r],cap))
    gross=float(gross_cost[~r].sum()+fractional_tail(w[r],gross_mass[r],cap))
    value=float(w[~r].sum())
    verify=matrix.A@fit.x-matrix.ub
    if verify.max(initial=0.)>3e-7 or (mode=='upper' and net>net_limit+4e-7):
        raise ArithmeticError(f'Unexpected numerical constraint error {verify.max()}')
    return Result('optimal' if fit.status==0 else 'bounded',lower_bound,r,net,gross,value,
                  elapsed,S,rows.total)
