"""Global affine lower bounds from sign laws, with certified tail compression."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "direct_roster"
sys.path.insert(0,str(OLD))
from sign_law import Problem, zeta
from quantile_review import Risk, base_constraints, deciles


@lru_cache(None)
def transport_matrices(m,k):
    cols=np.arange(m*k)
    coeffs=np.ones(m*k)
    mass=coo_matrix((coeffs,(np.repeat(np.arange(m),k),cols)),shape=(m,m*k))
    capacity=coo_matrix((coeffs,(np.tile(np.arange(k),m),cols)),shape=(k,m*k))
    return mass.tocsr(),capacity.tocsr()


def transport(masses,payoffs,capacity):
    """Max feasible signed payoff; zero state fills unused sign capacity."""
    if len(masses)==1:
        pos=np.sum(capacity[payoffs[0]==1])
        neg=np.sum(capacity[payoffs[0]==-1])
        return min(masses[0],pos)-max(0.,masses[0]-(1-neg))
    mass_A,cap_A=transport_matrices(len(masses),len(capacity))
    lp=linprog(-payoffs.ravel(),A_ub=cap_A,b_ub=capacity,
                A_eq=mass_A,b_eq=masses,bounds=(0,None),method="highs",
                options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not lp.success:
        return float(masses@(payoffs@capacity))
    return -lp.fun


@dataclass
class Cut:
    constant: float
    slope: np.ndarray

    def value(self, review):
        return self.constant+self.slope @ review


def make_cut(full, cents, gamma, success=.9, top=3):
    """Construct one valid affine cut; exact on modes satisfying the sign witness."""
    assert gamma.shape==(full.count,) and abs(gamma.sum()-1)<1e-8
    gross_prob=full.mass.sum(axis=1)
    weights=2*np.abs(cents).astype(float)
    weights *= 100/np.abs(cents).sum()
    mode=np.zeros((len(cents),2))
    chunks={}
    signbits=((full.signs[:,None]>>np.arange(full.bits))&1)
    for cases,src,valid,opposite in full.groups:
        flip=-1 if not full.positive[cases[0]] else 1
        matched=np.where(valid,gamma,0.)
        cdf=zeta(matched[opposite],full.bits)
        capacity=cdf[-1]-cdf[full.signs^full.full]
        alignment0,alignment1=np.ones(len(cents),dtype=bool),np.ones(len(cents),dtype=bool)
        for selected,subsets in full.row_subsets(cases):
            alignment0[selected]=np.all(subsets<=capacity+1e-10,axis=1)
            alignment1[selected]=np.all((1-success)*subsets<=capacity+1e-10,axis=1)
        for i in cases:
            q=full.mass[i]
            if not gross_prob[i]:
                continue
            for k,retained in enumerate((1.,1-success)):
                if retained==0:
                    continue
                if (alignment1 if k else alignment0)[i]:
                    # Numerical coherence check, retain a conservative error margin.
                    payout=retained*gross_prob[i]-1e-8
                else:
                    targets=np.flatnonzero(q)
                    ordered=np.lexsort((targets,-q[targets]))
                    ids=np.sort(targets[ordered[:top]])
                    key=(src,flip,tuple(ids))
                    if key not in chunks:
                        payoff=flip*(signbits[:,src,None]-signbits[:,ids])
                        encoded=(payoff+1) @ (3**np.arange(len(ids),dtype=int))
                        unique,first,idx=np.unique(encoded,return_index=True,return_inverse=True)
                        c=np.bincount(idx,weights=gamma)
                        chunks[key]=(payoff[first[c>0]].T,c[c>0])
                    payoff,capac=chunks[key]
                    active=retained*q[ids]
                    delta=max(0.,retained*gross_prob[i]-active.sum())
                    payout=transport(active,payoff,capac)-delta-1e-8
                mode[i,k]=payout*weights[i]
    return Cut(float(mode[:,0].sum()),mode[:,1]-mode[:,0])


def mean_transfer(full, cents, p):
    n=len(cents)
    matrix=-full.mass.T * cents[None,:] * (100/np.abs(cents).sum())
    matrix[full.pos,np.arange(n)] += full.mass.sum(axis=1)*cents*(100/np.abs(cents).sum())
    return matrix


def solve_lower(amount, risk, full, cuts, max_count=None, net=5.0, gross=8., value=40., seconds=7., initial_span=None, relax=False):
    n=len(amount)
    groups=deciles(amount)
    span=initial_span if initial_span is not None else (n-round(.8*n),n-round(.2*n))
    if max_count is not None:
        span=span[0],min(max_count,span[1])
    if span[1]<span[0]:
        return None, None, "infeasible"
    rows,low,high=base_constraints(risk,groups,*span,gross,value,None)
    b=full.bits
    rows=[np.r_[row,np.zeros(b)] for row in rows]
    rows.append(np.r_[np.zeros(n),np.ones(b)])
    low.append(-np.inf)
    high.append(net)
    denom=mean_transfer(full,amount,risk.success)
    for z,coefs in enumerate(denom):
        unit=np.zeros(b)
        unit[z]=-1.
        for sign in (1,-1):
            rows.append(np.r_[-sign*risk.success*coefs,unit])
            low.append(-np.inf)
            high.append(-sign*coefs.sum())
    for cut in cuts:
        rows.append(np.r_[cut.slope,np.zeros(b)])
        low.append(-np.inf)
        high.append(net-cut.constant)
    sol=milp(np.r_[np.ones(n),np.zeros(b)],integrality=None if relax else np.r_[np.ones(n),np.zeros(b)],
             bounds=Bounds(np.zeros(n+b),np.r_[np.ones(n),np.full(b,net)]),
             constraints=LinearConstraint(csr_matrix(rows),low,high),
             options={"time_limit":seconds,"mip_rel_gap":0})
    if sol.status==2:
        return None,None,"infeasible"
    lower=getattr(sol,"mip_dual_bound",None)
    if lower is not None and np.isfinite(lower):
        lower=max(span[0],int(np.ceil(lower-1e-6)))
    else:
        lower=span[0]
    roster=None if sol.x is None else sol.x[:n] if relax else sol.x[:n].round().astype(bool)
    return roster,lower,("optimal" if sol.success else "time_limit")
