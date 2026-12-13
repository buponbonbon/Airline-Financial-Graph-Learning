"""Transfer the fixed-roster breach diagnostic to two other archival publishers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from breach import cash_metrics, deciles, menu_ranking, run
from replay import OFFSETS


def jobs(inputs, seconds):
    shares=(.20,.50,.80)
    for site in ('sipoo','valkeakoski'):
        with np.load(inputs/f'{site}-input.npz') as data:
            issue,cents,posterior=[data[key] for key in ('issue','amount','posterior')]
        truth=np.load(inputs/f'{site}-truth.npy')
        months=np.unique(issue)
        assert len(months)==11,months
        for month,period in enumerate(months,start=1):
            mask=issue==period
            c=cents[mask]
            probs=posterior[mask]
            t=truth[mask]
            p=period+OFFSETS[probs.argmax(axis=1)]
            confidence=probs.max(axis=1)
            n=len(c)
            counts=[n-round(n*share) for share in shares]
            groups=deciles(c)
            for ranking,score in [('confidence',confidence),('monetary',-np.abs(c)*(1-confidence))]:
                for share,review in zip(shares,menu_ranking(score,groups,counts)):
                    net,gross,auto=cash_metrics(c,p,t,~review,.9)
                    row=dict(site=site,month=month,n=n,ranking=ranking,review_share=share,
                             first_breach=np.nan,net_expected_bound=net,gross_expected=gross,auto_value=auto)
                    yield row,c,p,t,review,seconds


def evaluate(job):
    row=job[0]
    if row['auto_value']<40:
        return row
    return run(job)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('--seconds',type=float,default=22.)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--out',type=Path,default=Path('breach-transfer.csv'))
    args=parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=[]
        for row in pool.map(evaluate,jobs(args.inputs,args.seconds)):
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out,index=False,float_format='%.10g')
