"""Adapt the earlier frozen external forecasts to the hard-cap input schema."""
import argparse
from pathlib import Path

import numpy as np

def stage(source,output,truth_only):
    output.mkdir(parents=True,exist_ok=True)
    for site in ('sipoo','valkeakoski'):
        if truth_only:
            np.save(output/f'{site}-evaluation.npy',np.load(source/f'{site}-truth.npy'))
            continue
        with np.load(source/f'{site}-input.npz') as d:
            issue=d['issue']
            period, month=np.unique(issue,return_inverse=True)
            assert len(period)==11
            posterior=d['posterior']
            targets=issue[:,None]+np.arange(-6,7)
            proposal=targets[np.arange(len(issue)),posterior.argmax(axis=1)]
            np.savez_compressed(output/f'{site}-choices.npz',month=month+1,
                                cents=d['amount'],proposal=proposal,
                                targets=targets,posterior=posterior)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--truth-only',action='store_true')
    a=p.parse_args()
    stage(a.source,a.output,a.truth_only)
