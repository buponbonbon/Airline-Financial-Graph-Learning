"""Check whether a development-only switch improves same-budget qualification."""

import argparse
from pathlib import Path

import pandas as pd


STATIC='static_gross'


def select(development):
    signatures=(development.groupby(['site','review_share','mode'],as_index=False)
        .agg(months=('month','nunique'),passed=('mean_pass','sum'),
             all_passed=('all_pass','sum'),value=('eligible','all')))
    results=[]
    for (site,share),block in signatures.groupby(['site','review_share']):
        direct=block[block['mode'].eq(STATIC)].iloc[0]
        others=block[~block['mode'].eq(STATIC)&block['value']&(block.passed>direct.passed)]
        mode=(others.sort_values(['all_passed','passed','mode'],ascending=[False,False,True]).iloc[0]['mode']
              if len(others) else STATIC)
        results.append(dict(site=site,review_share=share,chosen=mode,dev_static_pass=int(direct.passed),
                            dev_static_issue=bool(direct.value and 3*direct.passed>=2*direct.months)))
    return pd.DataFrame(results)


def compare(data):
    train=data[data.window.eq('dev')]
    assert not train.empty
    decisions=select(train)
    reference_counts=train.groupby(['site','review_share','mode']).month.nunique().unstack()
    assert reference_counts.nunique(axis=1).eq(1).all()
    holdout=data[data.window.eq('eval')]
    paired=holdout.merge(decisions,on=['site','review_share'],validate='many_to_one')
    ids=['site','month','review_share']
    key=ids+['n','reviewed','mean_pass','all_pass','forecast_all_pass']
    chosen=paired[paired['mode'].eq(paired.chosen)][key+['chosen']]
    base=paired[paired['mode'].eq(STATIC)][key]
    detail=base.merge(chosen,on=ids,suffixes=('_static','_gate'),validate='one_to_one')
    assert len(detail)==len(base) and (detail.reviewed_static==detail.reviewed_gate).all()
    assert (detail.n_static==detail.n_gate).all()
    union=holdout.groupby(ids,as_index=False).agg(hindsight_any=('mean_pass','any'))
    detail=detail.merge(union,on=ids,validate='one_to_one')
    budgets=(decisions[decisions.dev_static_issue]
             .groupby('site',as_index=False).review_share.min())
    fixed=detail.merge(budgets,on=['site','review_share'],validate='many_to_one')
    return decisions,detail,fixed


def summarize(rows):
    return dict(site_month_budgets=len(rows),static=int(rows.mean_pass_static.sum()),
                gate=int(rows.mean_pass_gate.sum()),
                gained=int((rows.mean_pass_gate&~rows.mean_pass_static).sum()),
                lost=int((~rows.mean_pass_gate&rows.mean_pass_static).sum()),
                hindsight_any=int(rows.hindsight_any.sum()),
                adaptive_choices=int(rows.chosen.ne(STATIC).sum()),
                static_all_draws=int(rows.all_pass_static.sum()),
                gate_all_draws=int(rows.all_pass_gate.sum()),
                static_forecast=int(rows.forecast_all_pass_static.sum()),
                gate_forecast=int(rows.forecast_all_pass_gate.sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('mode-gate-results'))
    a=p.parse_args()
    decisions,detail,fixed=compare(pd.read_csv(a.csv))
    a.out.mkdir(parents=True,exist_ok=True)
    decisions.to_csv(a.out/'development-choices.csv',index=False)
    detail.to_csv(a.out/'all-equal-budgets.csv',index=False)
    fixed.to_csv(a.out/'frozen-static-budgets.csv',index=False)
    print('All equal budgets',summarize(detail))
    print('Frozen budgets',summarize(fixed))
    print('Policy counts',decisions.chosen.value_counts().to_dict())
    for site,g in detail.groupby('site'):
        print(site,summarize(g))
