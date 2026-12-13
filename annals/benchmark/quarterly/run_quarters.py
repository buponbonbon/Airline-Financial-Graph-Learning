"""Run the recorded-period quarterly comparison at fixed operating profiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import pandas as pd

BENCH=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BENCH/'direct_roster'))
from run import run_batch


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--seconds',type=float,default=26.)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--include-perfect',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('quarters.csv'))
    opts=parser.parse_args()
    profiles=[(.9,5),(.9,10)]
    if opts.include_perfect:
        profiles.append((1.,5))
    jobs=[(opts.cache, p.name.removesuffix('-choices.npz'), 1, opts.seconds,
           str(BENCH/'external_replay'),profiles) for p in sorted(opts.cache.glob('*-choices.npz'))]
    if not jobs:
        parser.error('No prepared quarter files were found.')
    rows=[]
    with ProcessPoolExecutor(opts.jobs) as pool:
        for group in pool.map(run_batch,jobs):
            rows.extend(group)
            pd.DataFrame(rows).to_csv(opts.out,index=False,float_format='%.9g')
