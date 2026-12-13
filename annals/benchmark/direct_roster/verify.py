"""Compare threshold cuts and selected budgets with independent exhaustive solvers."""
from itertools import product

import numpy as np
from scipy.optimize import linprog

from quantile_review import Bucket, Risk, solve


def direct_bucket(weights,q,positive):
    event = np.array(list(product((0,1),repeat=len(weights))),dtype=float)
    loss = np.abs(event @ np.where(positive,weights,-weights))
    lp = linprog(-loss,A_eq=np.r_[np.ones((1,len(event))),event.T],
                 b_eq=np.r_[1,q],bounds=(0,None),method='highs')
    assert lp.success, lp.message
    return -lp.fun


def verify_bucket():
    rng = np.random.default_rng(870315)
    checked = 0
    for _ in range(160):
        m = int(rng.integers(2,8))
        w = rng.integers(1,28,m).astype(float)
        q = rng.choice(np.linspace(0,1,11),m)
        positive = rng.integers(0,2,m).astype(bool)
        p = float(rng.choice([.0,.1,.5,.9,1.]))
        b = Bucket(np.arange(m),w,q,positive,p,m)
        picked = rng.integers(0,2,m)
        got,_ = b.separation(picked)
        expected = direct_bucket(w,q*(1-p*picked),positive)
        assert abs(got-expected)<1e-8, (got,expected)
        candidate = rng.uniform(size=m)
        best, _ = b.separation(candidate)
        grid = [0,1,*b.locations]
        value = max(const+coef@candidate for const,coef in (b.cut(u) for u in grid))
        assert abs(best-value)<1e-8
        checked += 1
    return checked


def verify_workload():
    rng = np.random.default_rng(870316)
    checked = 0
    for case in range(36):
        n = 8
        amount = rng.integers(1,52,n)*rng.choice([-1,1],n)
        targets = np.broadcast_to(np.arange(3),(n,3))
        probs = rng.dirichlet([.6,.6,.6],n)
        proposed = probs.argmax(axis=1)
        p = float(rng.choice([.5,.9,1.]))
        r = Risk(amount,proposed,targets,probs,p)
        groups = np.array_split(np.argsort(np.abs(amount)),2)
        budgets = (2,6)
        caps = (float(rng.integers(10,40)),float(rng.integers(5,30)),float(rng.integers(18,62)))
        for gross_only in (False,True):
            optimal = []
            for mode in product((0,1),repeat=n):
                review = np.array(mode)
                k = review.sum()
                if not budgets[0] <= k <= budgets[1] or any(
                    abs(review[g].sum()-len(g)*k/n)>1+1e-7 for g in groups
                ):
                    continue
                e,g,v = r.metrics(review)
                if (2*g if gross_only else e)<=caps[0]+1e-7 and g<=caps[1]+1e-7 and v>=caps[2]-1e-7:
                    optimal.append(k)
            result = solve(r,groups,caps,budgets,seconds=10,use_gross=gross_only)
            assert result.optimal, (case,result)
            assert (None if result.review is None else result.review.sum()) == (min(optimal) if optimal else None)
            checked += 1
    return checked


if __name__=='__main__':
    print(f"{verify_bucket()} direct marginal LP comparisons and {verify_workload()} workload MILP comparisons passed.")
