"""Continuous relaxation of the exact hard-cap forecast gross constraint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, hstack, vstack

from forecast import ARMS, HERE, SITES
from forecast_bounds import roster_constraints


def capped_gross_lower_bound(c,p,t,q,k):
    n = len(c)
    amount = 100*np.abs(c)/np.abs(c).sum()
    wrong = (q*(t!=p[:,None])).sum(axis=1)
    costs = amount*wrong
    rows, limits = roster_constraints(amount)
    common = hstack([csr_matrix(rows),csr_matrix((len(limits),n+1))])
    # s_i >= (a_i x_i - theta) q_i. Minimize K theta + sum_i s_i - sum_i a_i q_i x_i.
    tail = hstack([diags(costs),csr_matrix(-wrong[:,None]),-diags(np.ones(n))])
    result = linprog(np.r_[-costs,k,np.ones(n)],A_ub=vstack((common,tail)).tocsr(),
                     b_ub=np.r_[limits,np.zeros(n)],
                     bounds=[(0,1)]*n+[(0,None)]*(n+1),method='highs')
    if not result.success:
        raise ArithmeticError(result.message)
    return float(costs.sum()+result.fun)


def main(root):
    results = []
    for site in SITES:
        for arm in ARMS:
            with np.load(root/'choices'/arm/f'{site}-choices.npz') as data:
                for month in (10,11):
                    take = data['month']==month
                    values = [data[k][take] for k in ('cents','proposal','targets','posterior')]
                    for k in (1,3):
                        lower = capped_gross_lower_bound(*values,k)
                        results.append(dict(site=site,arm=arm,month=month,cap=k,
                                            capped_gross_lb_pct=lower,
                                            gross_infeasible=lower>8.+1e-7))
    pd.DataFrame(results).to_csv(root/'capped-gross-bounds.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE)
    main(p.parse_args().root)
