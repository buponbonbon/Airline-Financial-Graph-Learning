"""Low-memory fallback for large forecast cohorts."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,vstack


def relaxation(base):
    n=base.n
    objective=np.r_[np.ones(n),np.zeros(base.width-n)]
    rows=np.repeat(np.arange(len(base.rows)),[len(x[0]) for x in base.rows])
    cols=np.concatenate([x[0] for x in base.rows])
    coeff=np.concatenate([x[1] for x in base.rows])
    matrix=coo_matrix((coeff,(rows,cols)),shape=(len(base.rows),base.width)).tocsr()
    high=np.isfinite(base.hi)
    low=np.isfinite(base.lo)
    result=linprog(objective,A_ub=vstack((matrix[high],-matrix[low])),
                   b_ub=np.r_[np.array(base.hi)[high],-np.array(base.lo)[low]],
                   bounds=[(0.,1.)]*n+[(0.,None)]*(base.width-n),
                   method='highs',options={'time_limit':10.})
    if result.status==2:
        return None,'lp_infeasible'
    if result.success:
        return int(np.ceil(result.fun-1.e-7)),'lp_bounded'
    return base.span[0],'menu_only'
