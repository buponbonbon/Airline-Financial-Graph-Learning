"""Prepare the separately held October issue cohort in Tyresö."""

import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--benchmark',type=Path,required=True)
    cli.add_argument('--raw',type=Path,required=True)
    cli.add_argument('--out',type=Path,default=HERE/'tyreso')
    args = cli.parse_args()
    benchmark = args.benchmark.resolve()
    sys.path[:0] = [str(benchmark/'external_replay')]
    import replay

    methods = load('municipal_forecast',benchmark/'direct_roster/prepare_2026.py')
    archive = load('supplier_payments',benchmark/'exact_workload/tyreso_inputs.py')
    manifest = pd.read_csv(args.raw/'manifest.csv')
    for line in manifest.itertuples():
        file = args.raw/f'{line.month}.xlsx'
        if sha256(file.read_bytes()).hexdigest()!=line.sha256:
            raise ValueError(f'Different official bytes for {line.month}')
    df,_,audit = archive.normalize(args.raw,manifest)
    delay, lastday = (30,31) if manifest.month.max() >= '2026-11' else (14,17)
    final_cut = pd.Period(manifest.month.max(),freq='M').end_time
    df['reference'] = 12*df.book.dt.year+df.book.dt.month-1
    population = df.payment_delay.le(delay)&df.cents.ne(0)&~df.multi_voucher
    staged = [(df.issue.between('2025-01-01','2025-08-31')&df.book.lt('2025-10-01')),
              (df.issue.between('2026-01-01','2026-04-30')&df.book.lt('2026-07-01')),
              df.issue.between('2026-10-01',f'2026-10-{lastday:02d}')]
    train, dev, late = [df.loc[population&take,['issue','reference','cents','supplier']].reset_index(drop=True)
                        for take in staged]
    assert len(late)>0 and late.issue.max()+pd.Timedelta(days=delay)<=final_cut
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'labels').mkdir(exist_ok=True)
    truth = late.pop('reference').to_numpy()
    label_path = args.out/'labels'/'tyreso-evaluation.npy'
    np.save(label_path,truth)
    for method,proposal,targets,posterior,params in methods.predict(train,dev,late,replay):
        if method=='vendor':
            np.savez_compressed(args.out/'tyreso-choices.npz',
                                month=late.issue.dt.month.to_numpy(),cents=late.cents.to_numpy(),
                                proposal=proposal, targets=targets,posterior=posterior)
            audit.update(fit_vouchers=len(train),calibration_vouchers=len(dev),test_vouchers=len(late),
                         payment_delay_days=delay,october_last_eligible_day=lastday,
                         development_loss=params[0],temperature=params[1],
                         supplier_shrinkage=params[2])
            pd.DataFrame([audit]).to_csv(args.out/'cohort.csv',index=False)
    print({k:audit[k] for k in ('fit_vouchers','calibration_vouchers','test_vouchers',
                               'payment_delay_days','october_last_eligible_day')},flush=True)


if __name__=='__main__':
    main()
