"""Frozen gross-first rosters and a simultaneous four-period certificate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from projection import calculate, rank_periods
from quantile_review import Risk, deciles, base_constraints


def run_batch(task):
    path,month,timeout=task
    with np.load(path) as source:
        ok=source["month"]==month
        transfer=[source[f][ok] for f in ("cents","proposal","targets","posterior")]
    cents,proposal,targets,q=transfer
    success=.9
    risk=Risk(*transfer,success)
    n=len(cents)
    groups=deciles(cents)
    span=(n-round(.8*n),n-round(.2*n))
    matrix,low,high=base_constraints(risk,groups,*span,100.,40.,None)
    opt=milp(-success*risk.gross,integrality=np.ones(n),bounds=Bounds(0,1),
            constraints=LinearConstraint(csr_matrix(matrix),low,high),
            options={"time_limit":14.,"mip_rel_gap":.0001})
    site=path.name.removesuffix("-choices.npz")
    record={"site":site,"month":month,"n":n}
    if opt.x is None:
        return record|{"status":"no_allocation"}
    selected=opt.x.round().astype(bool)
    e,g,v=risk.metrics(selected)
    assert span[0]<=selected.sum()<=span[-1] and v>=40-1e-6 and all(
        abs(selected[chunk].sum()-len(chunk)*selected.mean())<=1+1e-6 for chunk in groups
    )
    block=tuple(rank_periods(proposal,targets,q,cents)[0][:4])
    separate,joined,exact=calculate(*transfer,selected,success,block,seconds=timeout)
    record.update(reviews=int(selected.sum()),gross=g,value=v,net_separate=separate,
                  gap_mip=opt.mip_gap,net_four_period=joined,net_in_four_period=exact,
                  status="certified" if joined is not None else "block_solver_unresolved")
    if joined is not None:
        record.update(old_qualifies=separate<=5 and g<=8,projection_qualifies=joined<=5 and g<=8)
    if record.get("projection_qualifies"):
        # Frozen choices and block precede access to the reference array.
        known=np.load(path.with_name(f"{site}-evaluation.npy"))[ok]
        true=[cents,proposal,known[:,None],np.ones((n,1))]
        observed=Risk(*true,success)
        net_eval,g_eval,_=observed.metrics(selected)
        if net_eval>5 and g_eval<=8:
            _,y,_=calculate(*true,selected,success,block,seconds=timeout)
        else:
            y=net_eval
        record.update(net_eval=y,gross_eval=g_eval,qualified_eval=y is not None and y<=5 and g_eval<=8)
    print(record,flush=True)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=12.)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    jobs=[(path,m,args.seconds) for path in sorted(args.cache.glob("*-choices.npz")) for m in range(1,7)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=list(pool.map(run_batch,jobs))
    pd.DataFrame(records).to_csv(args.out,index=False,float_format="%.8g")
