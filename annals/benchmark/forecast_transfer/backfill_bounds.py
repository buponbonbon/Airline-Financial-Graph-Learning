"""Apply the new label-free relaxation to old pricing gaps and positive controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from forecast import HERE
from signed_failure_bound import lower_bound


def job(payload):
    panel, row, directory = payload
    site, month, k = row['site'],row['month'],row['cap']
    with np.load(directory/f'{site}-choices.npz') as f:
        take = f['month']==month
        args = [f[key][take] for key in ('cents','proposal','targets','posterior')]
    assert len(args[0])==row['n']
    t = monotonic()
    status, lower, cuts = lower_bound(*args,k)
    if row['status'] in ('optimal_init','optimal'):
        assert status!='infeasible'
        if lower is not None:
            assert lower<=row['work']+1e-6
    result = dict(panel=panel,site=site,month=month,cap=k,n=row['n'],
                  previous_status=row['status'],previous_lower=row.get('lower'),
                  previous_work=row.get('work'),status=status,lower=lower,cuts=cuts,
                  seconds=monotonic()-t)
    print(panel,site,month,k,status,lower,cuts,flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--transfer',type=Path,required=True)
    p.add_argument('--rusko',type=Path,required=True)
    p.add_argument('--municipal-cache',type=Path,required=True)
    p.add_argument('--kuopio-cache',type=Path,required=True)
    p.add_argument('--tyreso-cache',type=Path,required=True)
    p.add_argument('--transfer-cache',type=Path,required=True)
    p.add_argument('--rusko-cache',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'previous-pricing-bounds.csv')
    args = p.parse_args()
    cache = dict(akaa=args.municipal_cache,mynamaki=args.municipal_cache,
                 kuopio=args.kuopio_cache,tyreso=args.tyreso_cache,
                 sipoo=args.transfer_cache,valkeakoski=args.transfer_cache,rusko=args.rusko_cache)
    rows = []
    for batch,path in [('original',args.original),('transfer',args.transfer),('rusko',args.rusko)]:
        data = pd.read_csv(path).query('method=="capped_path" and status!="infeasible"')
        rows.extend((batch,r,cache[r['site']]) for r in data.to_dict('records'))
    if len(rows)!=31:
        raise ValueError('The reported comparison needs all 29 unresolved cells and 2 positive controls.')
    with ProcessPoolExecutor(1) as pool:
        result = []
        for row in pool.map(job,rows):
            result.append(row)
            pd.DataFrame(result).to_csv(args.out,index=False,float_format='%.12g')


if __name__=='__main__':
    main()
