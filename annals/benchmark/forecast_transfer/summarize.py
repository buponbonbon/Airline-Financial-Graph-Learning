"""Recheck the experiment counts and produce aggregate validation summaries."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import ARMS,HERE,SITES
from replay_holdout import verify_seal


def main(root):
    verify_seal(root)
    key = ['site','month','arm','cap']
    forecast = pd.read_csv(root/'results/capped-forecast.csv')
    assert len(forecast)==144 and not forecast.duplicated(key+['method']).any()
    signed = forecast.query('method=="capped_path"').copy()
    addon = pd.read_csv(root/'signed-failure-bounds.csv')
    signed = signed.merge(addon[key+['status','lower']],on=key,
                          suffixes=('','_screen'),validate='one_to_one')
    assert len(signed)==48
    finds = signed.status.eq('infeasible') | signed.status_screen.eq('infeasible')
    if 'work' in signed:
        assert not (finds & signed.work.notna()).any()
    rem_path = root/'results/remaining-exact.csv'
    if rem_path.exists():
        for line in (root/'results/remaining.sha256').read_text().splitlines():
            digest,name = line.split()
            assert sha256((root/'results'/name).read_bytes()).hexdigest()==digest
        rem = pd.read_csv(rem_path).query('method=="lower_bound_seeded_master"')
        signed = signed.merge(rem[key+['status','work']],on=key,how='left',
                              suffixes=('','_targeted'),validate='one_to_one')
        finds = finds | signed.status_targeted.eq('infeasible')
    signed['infeasible_combined'] = finds
    signed.to_csv(root/'combined-capped.csv',index=False)
    print(signed.groupby('arm').infeasible_combined.agg(['sum','count']),flush=True)
    historic = pd.read_csv(root/'previous-pricing-bounds.csv')
    resolved = historic.status.eq('infeasible')
    assert len(historic)==31 and historic.previous_work.notna().sum()==2
    assert not (resolved & historic.previous_work.notna()).any()
    print('historic closures',int(resolved.sum()),'median seconds',historic.loc[resolved].seconds.median(),
          'largest seconds',historic.loc[resolved].seconds.max(),flush=True)
    quality = pd.read_csv(root/'holdout-quality.csv')
    totals = []
    for arm in ARMS:
        arm_quality = quality.loc[quality.arm.eq(arm)]
        exposure = []
        for r in arm_quality.itertuples():
            with np.load(root/'choices'/arm/f'{r.site}-choices.npz') as d:
                take = d['month']==r.month
                assert take.sum()==r.n
                exposure.append(np.abs(d['cents'][take]).sum()/100)
        assert len(exposure)==len(SITES)*2
        totals.append(dict(arm=arm,n=arm_quality.n.sum(),amount_eur=sum(exposure),
                           log_loss=np.average(arm_quality.log_loss,weights=arm_quality.n),
                           accuracy=np.average(arm_quality.accuracy,weights=arm_quality.n),
                           brier=np.average(arm_quality.brier,weights=arm_quality.n),
                           gross_mismatch_pct=np.average(arm_quality.gross_mismatch_pct,weights=exposure)))
    total = pd.DataFrame(totals)
    assert total.n.eq(11429).all()
    total.to_csv(root/'holdout-summary.csv',index=False,float_format='%.12g')
    print(total.to_string(index=False),flush=True)
    print(quality.pivot(index=['site','month'],columns='arm',values='log_loss').to_string(),flush=True)

    expected = pd.read_csv(root/'results/expected-evaluation.csv')
    print(expected.loc[expected.reviews.notna()].to_string(index=False),flush=True)
    menu = pd.read_csv(root/'results/rankings-evaluation.csv')
    assert len(menu)==144 and menu.archive_pass.notna().all()
    print(menu.groupby(['arm','method','share']).archive_pass.sum().to_string(),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE)
    main(p.parse_args().root)
