"""Amount-constrained additive selection with a Lagrangian certificate."""
import numpy as np

from .joint_selection import Moments, improve


def certified_additive(seed, groups, cost, value, limits):
    low, high = limits
    quotas = [int(seed[g].sum()) for g in groups]
    feasible = improve(seed,groups,Moments(value[:,None]*0.,value[:,None]*0.,cost,value),
                       "additive",high,steps=100,width=12,value_limits=limits)
    primal = cost[feasible].sum()
    lower = -np.inf
    tol = 1e-13

    def evaluate(lagrange):
        nonlocal feasible,primal,lower
        adjusted = cost+lagrange*value
        selected = np.concatenate([g[np.argsort(adjusted[g],kind="stable")[:k]]
                                   for g,k in zip(groups,quotas,strict=True)])
        exposure = value[selected].sum()
        gross = cost[selected].sum()
        dual = gross+lagrange*(exposure-(high if lagrange>=0 else low))
        lower = max(lower,dual)
        if low-tol<=exposure<=high+tol and gross<primal-tol:
            feasible = np.zeros(len(seed),dtype=bool)
            feasible[selected] = True
            primal = gross
        return exposure

    unconstrained = evaluate(0.)
    if unconstrained<low-tol or unconstrained>high+tol:
        boundary = low if unconstrained<low-tol else high
        outer = -1. if unconstrained<low-tol else 1.
        for _ in range(32):
            exposure = evaluate(outer)
            if (outer>0 and exposure<=boundary) or (outer<0 and exposure>=boundary):
                break
            outer *= 2
        lo, hi = sorted((0.,outer))
        for _ in range(28):
            mid = (lo+hi)/2
            if evaluate(mid)>boundary:
                lo = mid
            else:
                hi = mid
    assert lower <= primal+2e-12
    assert low-1e-12<=value[feasible].sum()<=high+1e-12
    assert all(feasible[g].sum()==k for g,k in zip(groups,quotas,strict=True))
    return feasible, max(0.,primal-lower)
