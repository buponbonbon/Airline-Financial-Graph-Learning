"""Verify the Rusko June and October optima using explicit failure-set enumeration."""

from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def enumerate_feasibility(cents, proposal, target, k, additive, budget):
    """Use a second MILP and add constraints from explicitly enumerated failures."""
    n = len(cents)
    weights = 100 * np.abs(cents) / np.abs(cents).sum()
    wrong = np.flatnonzero(proposal != target)
    span = n-round(.8*n), min(n-round(.2*n),budget)
    cap = 2.5 if additive else 8.
    labels, inverse = np.unique(np.r_[proposal[wrong],target[wrong]],return_inverse=True)
    p,q = np.split(inverse, 2)
    signed = 100*cents[wrong]/np.abs(cents).sum()
    transfers = [weights[wrong]]
    caps = [cap]
    if not additive:
        for bits in product((-1,1), repeat=len(labels)):
            signs = np.asarray(bits)
            loss = (signs[p]-signs[q])*signed
            if np.any(loss):
                transfers.append(loss)
                caps.append(5.)
    grid = np.arange(n)
    rows = [np.ones(n),weights]
    lower, upper = [span[0],-np.inf], [span[1],60.]
    for group in np.array_split(np.argsort(np.abs(cents),kind='stable'), min(10,n)):
        row = np.full(n,-len(group)/n)
        row[group] += 1
        rows.append(row)
        lower.append(-1.)
        upper.append(1.)
    seen = set()
    for _ in range(160):
        sol = milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0,1),
                   constraints=LinearConstraint(coo_matrix(np.array(rows)).tocsr(),lower,upper),
                   options={'time_limit':12.,'mip_rel_gap':0.})
        if sol.status==2:
            return None
        if not sol.success:
            raise ArithmeticError(sol.message)
        roster = sol.x[grid]>.5
        changed = False
        for index,(loss,limit) in enumerate(zip(transfers,caps)):
            keep = roster[wrong]
            candidate = np.flatnonzero(keep & (loss>0))
            # Combinations include size zero and prove the chosen failure maximizer.
            # In fixed-sign scenarios, fewer than k positive candidates require all.
            subset_size = min(k,len(candidate))
            if subset_size<=1:
                subset = max(combinations(candidate,subset_size),
                             key=lambda s:sum(loss[j] for j in s))
            else:
                subset = tuple(candidate[np.argsort(loss[candidate])[-subset_size:]])
                assert all(loss[i]>=loss[j] for i in subset
                           for j in set(candidate)-set(subset))
            total = float(loss[~keep].sum()+sum(loss[j] for j in subset))
            if total>limit+1e-7:
                key = index,tuple(sorted(subset))
                if key in seen:
                    raise ArithmeticError('Existing verification constraint violated')
                seen.add(key)
                row = np.zeros(n)
                row[wrong] = -loss
                row[wrong[list(subset)]] = 0.
                rows.append(row)
                lower.append(-np.inf)
                upper.append(limit-float(loss.sum()))
                changed = True
        if not changed:
            return roster
    raise ArithmeticError('Verification exhausted the cut limit')


def main(folder):
    labels = np.load(folder/'labels/rusko-evaluation.npy')
    with np.load(folder/'choices/rusko-choices.npz') as data:
        for m,k,additive,work in ((6,1,True,170),(6,1,False,92),
                                  (10,3,True,None),(10,3,False,104)):
            use = data['month']==m
            args = data['cents'][use],data['proposal'][use],labels[use],k,additive
            n = int(use.sum())
            if work is None:
                assert enumerate_feasibility(*args,budget=n) is None
                print(m,k,'additive: infeasible',flush=True)
            else:
                floor = n-round(.8*n)
                if work>floor:
                    assert enumerate_feasibility(*args,budget=work-1) is None
                roster = enumerate_feasibility(*args,budget=work)
                assert roster is not None and roster.sum()==work
                print(m,k,'additive' if additive else 'signed','optimal',work,flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
