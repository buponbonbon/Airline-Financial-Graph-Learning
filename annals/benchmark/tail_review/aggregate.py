"""Summarize fixed-budget and development-selected adaptive replays."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rollup(input_dir):
    inputs=sorted(input_dir.glob('*-monthly.csv'))
    if not inputs:
        raise ValueError('No completed replay sites.')
    raw=pd.concat(pd.read_csv(p) for p in inputs)
    names=['site','window','month','mode','review_share']
    out=[]
    for tags,rows in raw.groupby(names):
        all_defined=rows.net.notna().all()
        means=rows[['net','gross','value','predicted_net','predicted_gross']].mean()
        metrics=dict(net=means.net,gross=means.gross,value=means.value,
                     predicted_net=means.predicted_net,predicted_gross=means.predicted_gross)
        eligible=all_defined and rows.value.min()>=40.-1e-7
        out.append(dict(zip(names,tags))|metrics|dict(
                    n=int(rows.n.iloc[0]),reviewed=int(rows.reviewed.iloc[0]),
                    exact=rows.solution.eq('optimal').all(),eligible=eligible,
                    mean_pass=bool(eligible and means.net<=5. and means.gross<=8.),
                    all_pass=rows.qualified.all(),forecast_all_pass=rows.forecast_qualified.all(),
                    peer_changes=rows.peer_changes.mean(),covered=all_defined))
    scores=pd.DataFrame(out)
    frozen=[]
    for (site,mode),early in scores[scores.window.eq('dev')].groupby(['site','mode']):
        scale=early.groupby('review_share').agg(proportion=('mean_pass','mean'),all_floor=('eligible','all'))
        acceptable=scale[scale.all_floor&(scale.proportion>=2/3)]
        dec=min(acceptable.index) if len(acceptable) else np.nan
        later=scores[scores.window.eq('eval')&scores.site.eq(site)&scores['mode'].eq(mode)]
        selected=later[later.review_share.eq(dec)]
        frozen.append(dict(site=site,mode=mode,share=dec,dev_issues=int(early.month.nunique()),
                           months=len(selected),passed=int(selected.mean_pass.sum()),
                           all_draw_passed=int(selected.all_pass.sum()),forecast_valid=int(selected.forecast_all_pass.sum()),
                           reviews=int(selected.reviewed.sum())))
    return scores,pd.DataFrame(frozen)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--prefix',default='rollup')
    a=p.parse_args()
    scores,frozen=rollup(a.input)
    scores.to_csv(a.input/f'{a.prefix}-budget.csv',index=False,float_format='%.8g')
    frozen.to_csv(a.input/f'{a.prefix}-frozen.csv',index=False,float_format='%.8g')
    print(frozen.to_string(index=False))
