"""Create quarter replays with forecast and evaluation arrays kept separate."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'exact_workload'),str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
import replay
import tyreso_inputs
from prepare_2026 import predict


def kuopio(cached, dest):
    with np.load(cached/'kuopio-choices.npz') as f:
        train=f['month']>=7
        keys={k:f[k][train] for k in f.files}
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/'kuopio-choices.npz',**keys)
    np.save(dest/'kuopio-evaluation.npy',np.load(cached/'kuopio-evaluation.npy')[train])


def tyreso(location, dest):
    locations=pd.read_csv(location/'manifest.csv')
    data,_,stats=tyreso_inputs.normalize(location,locations)
    data=data[data.payment_delay.le(30)&data.cents.ne(0)].copy()
    data['reference']=data.book.dt.year*12+data.book.dt.month-1
    features=['issue','reference','cents','supplier']
    train,development,evaluation=[data.loc[data.issue.between(a,b),features].copy()
       for a,b in [('2025-01-01','2025-08-31'),('2026-01-01','2026-04-30'),('2026-07-01','2026-09-30')]]
    known=evaluation.pop('reference').to_numpy()
    dest.mkdir(exist_ok=True,parents=True)
    for key,proposal,targets,posterior,_ in predict(train,development,evaluation,replay):
        if key=='vendor':
            assert len(known)==len(proposal)
            np.savez_compressed(dest/'tyreso-q3-choices.npz',month=np.ones(len(known),int),
                            cents=evaluation.cents.to_numpy(),proposal=proposal,targets=targets,posterior=posterior)
            np.save(dest/'tyreso-q3-evaluation.npy',known)
    print('Tyresö',len(train),len(development),len(known),flush=True)


def kuopio_quarter(cached,dest):
    with np.load(cached/'kuopio-choices.npz') as f:
        pick=np.isin(f['month'],[7,8,9])
        keys={k:f[k][pick] if k!='month' else np.ones(pick.sum(),int) for k in f.files}
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/'kuopio-q3-choices.npz',**keys)
    np.save(dest/'kuopio-q3-evaluation.npy',np.load(cached/'kuopio-evaluation.npy')[pick])
    print('Kuopio Q3',int(pick.sum()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',choices=('kuopio','tyreso','kuopio-monthly'))
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    {'kuopio':kuopio_quarter,'tyreso':tyreso,'kuopio-monthly':kuopio}[a.site](a.source,a.dest)
