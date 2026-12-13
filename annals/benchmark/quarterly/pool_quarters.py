"""Pool selected issue months while keeping the original accounting buckets."""

import argparse
from pathlib import Path

import numpy as np


def pool(source, site, quarter, output):
    months=range(3*quarter-2,3*quarter+1)
    with np.load(source/f'{site}-choices.npz') as arrays:
        eligible=np.isin(arrays['month'],list(months))
        if set(arrays['month'][eligible])!=set(months):
            raise ValueError('The prepared source does not cover the whole quarter.')
        forecasts={field: arrays[field][eligible] for field in arrays.files}
    forecasts['month']=np.ones(int(eligible.sum()),dtype=int)
    labels=np.load(source/f'{site}-evaluation.npy')[eligible]
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/f'{site}-q{quarter}-choices.npz',**forecasts)
    np.save(output/f'{site}-q{quarter}-evaluation.npy',labels)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('site')
    p.add_argument('quarter',type=int,choices=range(1,5))
    p.add_argument('output',type=Path)
    a=p.parse_args()
    pool(a.source,a.site,a.quarter,a.output)
