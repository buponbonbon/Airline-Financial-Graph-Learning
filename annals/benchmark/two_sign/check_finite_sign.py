"""Check the finite-sign model against explicit joint outcome enumeration."""

from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog

from finite_sign import fractional_tail, projection, solve


def enumeration(c,p,t,q,roster,k):
    n=len(c)
    periods=np.unique(np.r_[p,t.ravel()])
    past=np.zeros((n,t.shape[1],len(periods)))
    for i in range(n):
        for j in range(t.shape[1]):
            past[i,j,np.searchsorted(periods,p[i])]+=c[i]
            past[i,j,np.searchsorted(periods,t[i,j])]-=c[i]
    past*=100./np.abs(c).sum()
    reviewed=np.flatnonzero(roster)
    failed=[p for amount in range(min(len(reviewed),k)+1)
            for p in combinations(reviewed,amount)]
    selections=[np.array([not r or i in choice for i,r in enumerate(roster)])
                for choice in failed]
    algebra, value=[], []
    for assignment in product(range(q.shape[1]),repeat=n):
        transfer=past[np.arange(n),assignment]
        value.append(max(np.abs(transfer[decisions].sum(axis=0)).sum() for decisions in selections))
        algebra.append((np.array(assignment)[:,None]==np.arange(q.shape[1])).ravel())
    opt=linprog(-np.asarray(value),A_eq=np.array(algebra).T,b_eq=q.ravel(),
                bounds=(0,None),method='highs')
    assert opt.success
    return -opt.fun


def main():
    rng=np.random.default_rng(20261212)
    proofs=0
    for _ in range(32):
        c=rng.choice((-1,1),4)*rng.integers(2,500,size=4)
        p=rng.integers(0,2,size=4)
        t=np.tile(np.arange(3),(4,1))
        q=rng.dirichlet(np.ones(3),size=4)
        r=rng.random(4)>.5
        k=int(rng.integers(1,3))
        reduced,tail,_=projection(c,p,t,q,2)
        exact=enumeration(c,p,t,q,r,k)
        for z in (t,reduced):
            fitted=solve(c,p,z,q,t,np.zeros(len(c)),k,'risk',fixed=r,span=(0,len(c)),
                         thresholds=(300.,100.,0.))
            oracle=enumeration(c,p,z,q,r,k)
            assert fitted.status=='optimal' and abs(fitted.net-oracle)<1e-7
            proofs+=1
        weight=100*np.abs(c)/np.abs(c).sum()
        delta=2.*(weight[~r]@tail[~r]+fractional_tail(weight[r],tail[r],k))
        assert abs(exact-oracle)<=delta+1e-8
    print(f'{proofs} exact finite-sign comparisons and 32 projection bounds verified.',flush=True)


if __name__=='__main__':
    main()
