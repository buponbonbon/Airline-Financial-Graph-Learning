"""Derive independent feasibility lower bounds on the locked October–November batches."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from quantile_review import Risk, deciles, base_constraints


def gross_minimum(risk, groups, span, relax):
    x,A,B = base_constraints(risk,groups,*span,100.,40.,None)
    sol=milp(-risk.success*risk.gross,integrality=np.full(risk.n,not relax,dtype=int),bounds=Bounds(0,1),
             constraints=LinearConstraint(csr_matrix(x),A,B),options={"time_limit":20.})
    if sol.x is None: raise RuntimeError(sol.message)
    if relax:
        if not sol.success:
            raise RuntimeError(sol.message)
        metric=float(risk.gross.sum()+sol.fun)
        return metric,None
    actual=float(risk.gross.sum()-risk.success*risk.gross@sol.x.round())
    lower=float(risk.gross.sum()+sol.mip_dual_bound)
    return min(actual,lower),actual


def jensen_minimum(risk, cents, proposal, targets, probabilities, span, groups, relax):
    all_buckets, idx = np.unique(np.r_[proposal,targets.ravel()],return_inverse=True)
    n=risk.n
    src,tgt=idx[:n],idx[n:].reshape(targets.shape)
    w=np.sign(cents)*risk.absval
    means=np.zeros((len(all_buckets),n))
    for j in range(targets.shape[1]):
        q=probabilities[:,j]*w
        cols=np.arange(n)
        np.add.at(means,(src,cols),q)
        np.add.at(means,(tgt[:,j],cols),-q)
    m=len(all_buckets)
    x,L,U=base_constraints(risk,groups,*span,8.,40.,None)
    all_rows=[np.r_[r,np.zeros(m)] for r in x]
    for k,d in enumerate(means):
        abs_k=np.zeros(m)
        abs_k[k]=-1
        for sign in (-1,1):
            all_rows.append(np.r_[-sign*risk.success*d,abs_k])
            L.append(-np.inf)
            U.append(-sign*d.sum())
    sol=milp(np.r_[np.zeros(n),np.ones(m)],integrality=np.r_[np.full(n,not relax,dtype=int),np.zeros(m,dtype=int)],
             bounds=Bounds(np.zeros(n+m),np.r_[np.ones(n),np.full(m,np.inf)]),
             constraints=LinearConstraint(csr_matrix(all_rows),L,U),options={"time_limit":20.})
    if sol.status==2:
        return "infeasible_gross_and_value",None
    if sol.x is None:
        return "unresolved",None
    return "computed",(float(sol.fun) if sol.success else None) if relax else float(sol.mip_dual_bound)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--months",nargs="+",type=int,default=[10,11,12])
    p.add_argument("--relax",action="store_true",help="Use a continuous lower bound")
    args=p.parse_args()
    output=[]
    for path in sorted(args.cache.glob("*-choices.npz")):
        with np.load(path) as data:
            for month in args.months:
                rows=data["month"]==month
                amount,proposal,target,prob=(data[k][rows] for k in ("cents","proposal","targets","posterior"))
                n=len(amount)
                span=(n-round(.8*n),n-round(.2*n))
                groups=deciles(amount)
                risk=Risk(amount,proposal,target,prob,.9)
                bound,incumbent=gross_minimum(risk,groups,span,args.relax)
                if bound>8:
                    result=("infeasible_gross_and_value",None)
                else:
                    result=jensen_minimum(risk,amount,proposal,target,prob,span,groups,args.relax)
                outcome=dict(site=path.name.split("-choices")[0],month=month,
                    lower_minimum_gross=bound,found_minimum_gross=incumbent,
                    jensen_status=result[0],lower_minimum_jensen=result[1])
                output.append(outcome)
                print(outcome,flush=True)
    pd.DataFrame(output).to_csv(args.out,index=False,float_format="%.8g")


if __name__=="__main__":
    main()
