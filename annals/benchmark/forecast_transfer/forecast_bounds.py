"""Diagnose roster infeasibility using optimistic zero-failure lower bounds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from forecast import ARMS, HERE, SITES


def roster_constraints(weight):
    n = len(weight)
    review = np.ones(n)
    rows = [review,-review,weight]
    caps = [n-round(.2*n),round(.8*n)-n,60.]
    groups = np.array_split(np.argsort(weight,kind='stable'),10)
    for group in groups:
        row = np.full(n,-len(group)/n)
        row[group] += 1
        rows.extend((row,-row))
        caps.extend((1.,1.))
    return np.asarray(rows),np.asarray(caps)


def lower_bounds(c,p,t,q):
    n = len(c)
    value = np.abs(c).sum()
    weight = 100*np.abs(c)/value
    signed = 100*c/value
    wrong = weight*(q*(t!=p[:,None])).sum(axis=1)
    rows,caps = roster_constraints(weight)
    fit = linprog(-wrong,A_ub=rows,b_ub=caps,bounds=(0,1),method='highs')
    if not fit.success:
        raise ArithmeticError(f'Common continuous roster constraints failed: {fit.message}')
    smallest_gross = wrong.sum()+fit.fun
    if smallest_gross>8.+1e-7:
        return smallest_gross,None,'gross'
    periods = np.unique(np.r_[p.ravel(),t.ravel()])
    source = (p[:,None]==periods).astype(float)
    target = (q[:,:,None]*(t[:,:,None]==periods[None,None,:])).sum(axis=1)
    mu = signed[:,None]*(source-target)
    # At zero failures, E[net] >= ||E[signed transfer]||_1.
    b = len(periods)
    gross_rows = np.vstack([rows,-wrong])
    gross_caps = np.r_[caps,8.-wrong.sum()]
    mean = mu.sum(axis=0)
    matrix = np.vstack([np.c_[gross_rows,np.zeros((len(gross_rows),b))],
                        np.c_[-mu.T,-np.eye(b)],np.c_[mu.T,-np.eye(b)]])
    bounds = [(0,1)]*n + [(0,None)]*b
    jensen = linprog(np.r_[np.zeros(n),np.ones(b)],A_ub=matrix,
                     b_ub=np.r_[gross_caps,-mean,mean],bounds=bounds,method='highs')
    if not jensen.success:
        raise ArithmeticError(f'Conditional Jensen LP failed: {jensen.message}')
    return smallest_gross,jensen.fun,'jensen' if jensen.fun>5.+1e-7 else 'unresolved_by_lp'


def main(root):
    results = []
    for site in SITES:
        for arm in ARMS:
            with np.load(root/'choices'/arm/f'{site}-choices.npz') as data:
                for month in (10,11):
                    take = data['month']==month
                    arguments = [data[k][take] for k in ('cents','proposal','targets','posterior')]
                    gross,net,barrier = lower_bounds(*arguments)
                    results.append(dict(site=site,arm=arm,month=month,
                                        optimistic_gross_lb_pct=gross,
                                        optimistic_net_lb_pct_given_gross_8=net,barrier=barrier))
    pd.DataFrame(results).to_csv(root/'forecast-lower-bounds.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE)
    main(p.parse_args().root)
