"""Verify the exact additive hard-cap objective against joint enumeration."""

from itertools import product

import numpy as np
from scipy.optimize import linprog

from forecast_guard import BoundsModel, fraction_top
from quantile_review import Risk


def exact_joint(weights,probabilities,k):
    outcomes=np.array(list(product((0,1),repeat=len(weights))))
    contributions=np.sort(outcomes*weights[None,:],axis=1)[:,-k:].sum(axis=1)
    opt=linprog(-contributions,A_eq=np.r_[np.ones((1,len(outcomes))),outcomes.T],
                b_eq=np.r_[1.,probabilities],bounds=(0.,None),method='highs')
    assert opt.success
    return float(-opt.fun)


def check():
    rng=np.random.default_rng(68226)
    for _ in range(75):
        n=int(rng.integers(2,8))
        amount=rng.uniform(.01,100.,size=n)
        probability=rng.uniform(0.,1.,size=n)
        k=int(rng.integers(1,n+1))
        first=exact_joint(amount,probability,k)
        second=fraction_top(amount,probability,k)
        assert abs(first-second)<1e-6,(first,second)
    for k in (1,3):
        n=9
        amount=np.arange(20,20+n)
        p=np.zeros(n,dtype=int)
        t=np.ones((n,1),dtype=int)
        q=rng.uniform(0.,.15,(n,1))
        model=BoundsModel(Risk(amount,p,t,q,1.),k,True)
        options=[np.array(r,dtype=bool) for r in product((0,1),repeat=n)]
        exact=[int(r.sum()) for r in options if model.acceptable(r)]
        lower,roster,status=model.solve(10.)
        if exact:
            assert status=='optimal' and roster.sum()==lower==min(exact)
        else:
            assert status=='infeasible'
    print('75 exact gross-risk comparisons and two exhaustive roster checks passed.')


if __name__=='__main__':
    check()
