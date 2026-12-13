"""Recheck three reported adaptive configurations with longer integer runs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import adaptive


def verify_cases(root, result):
    adaptive.MIP_SECONDS=17.
    output=[]
    for site,month,share in [('mynamaki',2,.5),('kuopio',6,.2),('kuopio',7,.5)]:
        settings=pd.read_csv(result/f'{site}-latent-model.csv').iloc[0]
        arrays=adaptive.load(None,root/'eval',site)
        chosen=arrays[0]%12+1==month
        close=adaptive.Close(*(x[chosen] for x in arrays[:3]),
                             adaptive.normalized(arrays[3][chosen]),(settings.rho,settings.strength))
        truth=np.load(root/'eval'/f'{site}-truth.npy')[chosen]
        for mode in ('static_gross','adaptive_gross','information'):
            for seed in adaptive.SEEDS:
                metrics=close.replay(truth,.9,mode,share,seed)
                output.append(dict(site=site,month=month,**metrics))
    return pd.DataFrame(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('prepared'))
    p.add_argument('--results',type=Path,default=Path('results'))
    a=p.parse_args()
    verify_cases(a.inputs,a.results).to_csv(a.results/'adaptive-confirm.csv',index=False)
