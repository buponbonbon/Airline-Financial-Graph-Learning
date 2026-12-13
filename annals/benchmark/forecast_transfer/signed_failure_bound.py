"""Add valid hard-cap cuts from fixed period signs and exact failure marginals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from forecast import ARMS, HERE, SITES
from forecast_bounds import roster_constraints


def extreme_probabilities(mass, gain, k):
    order = np.argsort(-gain,kind='stable')
    available = mass[...,order]
    used = np.minimum(available,np.maximum(0.,k-np.cumsum(available,axis=-1)+available))
    return used[...,np.argsort(order)]


def sign_subset(p,t,q,weight):
    periods, index = np.unique(np.r_[p,t.ravel()],return_inverse=True)
    n = len(p)
    pick, alternatives = index[:n],index[n:].reshape(t.shape)
    distribution = np.zeros((n,len(periods)))
    np.add.at(distribution,(np.arange(n)[:,None],alternatives),q)
    importance = weight @ distribution + np.bincount(pick,weights=weight,minlength=len(periods))
    active = np.sort(np.argsort(-importance,kind='stable')[:min(8,len(periods))])
    pattern = np.ones((1<<len(active),len(periods)))
    pattern[:,active] = np.asarray(list(product((-1.,1.),repeat=len(active))))
    # Other periods may follow either common sign. Their probabilities are preserved.
    signs = np.unique(np.r_[pattern,-pattern],axis=0)
    return signs[:,pick],signs @ distribution.T


def lower_bound(c,p,t,q,k,budget=18.):
    start = monotonic()
    weight = 100*np.abs(c)/np.abs(c).sum()
    signed = np.sign(c)*weight
    base,limits = roster_constraints(weight)
    n = len(c)
    kept,means = sign_subset(p,t,q,weight)
    qplus = np.clip((1.-kept*means)*.5,0.,1.)*((kept*signed[None,:])>0.)
    mu = signed[None,:]*(kept-means)
    chance = (q*(t!=p[:,None])).sum(axis=1)
    gross = weight*chance
    rows, caps = list(base),list(limits)
    mu_total = mu.sum(axis=1)
    seen = set()
    last = None
    for iteration in range(60):
        remaining = budget-(monotonic()-start)
        if remaining<=.01:
            return 'bounded',last,len(seen)
        fit = linprog(np.ones(n),A_ub=csr_matrix(np.asarray(rows)),b_ub=caps,bounds=(0,1),
                      method='highs',options={'time_limit':remaining})
        if fit.status==2:
            return 'infeasible',None,len(seen)
        if not fit.success:
            if fit.status!=1:
                raise ArithmeticError(fit.message)
            return 'bounded',last,len(seen)
        x = np.clip(fit.x,0.,1.)
        last = float(fit.fun)
        g = weight*extreme_probabilities(chance,weight*x,k)
        added = False
        if gross.sum()+(-gross+g)@x>8.+1e-7:
            key = -1,g.tobytes()
            if key not in seen:
                rows.append(-gross+g)
                caps.append(8.-gross.sum())
                seen.add(key)
                added = True
        s = extreme_probabilities(qplus,weight*x,k)
        bound = mu_total - mu@x + 2.*(s@(weight*x))
        violated = np.flatnonzero(bound>5.+1e-7)
        for j in violated[np.argsort(-bound[violated],kind='stable')[:10]]:
            coef = 2.*weight*s[j]
            key = int(j),coef.tobytes()
            if key not in seen:
                rows.append(-mu[j]+coef)
                caps.append(5.-mu_total[j])
                seen.add(key)
                added = True
        if not added:
            return 'relaxation_feasible',last,len(seen)
    return 'bounded',last,len(seen)


def verify_fixed_sign():
    """Compare the greedy bound against explicit categorical/failure laws."""
    rng = np.random.default_rng(20261211)
    for _ in range(48):
        n = 4
        count = 3
        k = int(rng.integers(1,3))
        categories = np.arange(count)
        probabilities = rng.dirichlet(np.ones(count),size=n)
        amount = rng.uniform(0,1,n)*rng.choice((-1,1),n)
        signs = rng.choice((-1,1),count)
        primary = rng.integers(0,count,n)
        reviewed = rng.random(n)>.35
        delta = amount[:,None]*(signs[primary][:,None]-signs[None,:])
        qplus = (probabilities*(delta>0)).sum(axis=1)*reviewed
        automatic = (delta*probabilities*(~reviewed)[:,None]).sum()
        greedy = automatic + 2.*np.abs(amount)@extreme_probabilities(qplus,np.abs(amount),k)
        reviewers = np.flatnonzero(reviewed)
        failures = [subset for size in range(min(k,len(reviewers))+1)
                    for subset in combinations(reviewers,size)]
        assignment = np.asarray(list(product(categories,repeat=n)))
        rewards, fitted = [], []
        for labels in assignment:
            vector = delta[np.arange(n),labels]
            constant = vector[~reviewed].sum()
            rewards.append(constant+max(sum(vector[i] for i in subset) for subset in failures))
            fitted.append((labels[:,None]==categories).ravel())
        fit = linprog(-np.asarray(rewards),A_eq=np.asarray(fitted).T,b_eq=probabilities.ravel(),
                      bounds=(0,None),method='highs')
        assert fit.success and abs(greedy+fit.fun)<1e-8
    print('48 fixed-sign values agree with an explicit finite-law linear program.',flush=True)


def run(task):
    root,arm,site,month,k = task
    with np.load(root/'choices'/arm/f'{site}-choices.npz') as data:
        take = data['month']==month
        args = [data[x][take] for x in ('cents','proposal','targets','posterior')]
    start = monotonic()
    status,lower,cuts = lower_bound(*args,k)
    result = dict(arm=arm,site=site,month=month,cap=k,status=status,
                  lower=lower,cuts=cuts,seconds=monotonic()-start)
    print(result,flush=True)
    return result


def main(root):
    verify_fixed_sign()
    jobs = [(root,arm,site,m,k) for arm in ARMS for site in SITES
            for m in (10,11) for k in (1,3)]
    with ProcessPoolExecutor(1) as pool:
        rows = []
        for row in pool.map(run,jobs):
            rows.append(row)
            pd.DataFrame(rows).to_csv(root/'signed-failure-bounds.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE)
    main(parser.parse_args().root)
