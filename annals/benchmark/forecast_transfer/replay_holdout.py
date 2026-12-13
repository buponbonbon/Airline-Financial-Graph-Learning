"""Freeze and score matched forecast-only rosters for the late 2025 cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast import ARMS, HERE, SITES, capped_weights, load_rusko


THRESHOLDS = (5.,8.,40.)
MONTHS = (10,11)
REVIEW_SHARES = (.20,.35,.50,.65)
TOL = 1e-7


def contexts(root, arm, site, month, kit):
    return kit.cap.get_inputs(root/'choices'/arm,site,month)


def cap_task(task):
    benchmark, root, arm, site, month, k, seconds = task
    kit = load_rusko(benchmark).benchmark(benchmark)
    rows = kit.cap.job((root/'choices'/arm,site,month,5.,k,seconds,12.,False,False,False))
    return [(dict(arm=arm,**row),r) for row,r in rows]


def expected_task(task):
    benchmark, root, arm, site, month = task
    kit = load_rusko(benchmark).benchmark(benchmark)
    from quantile_review import Risk, solve

    _,c,p,t,q = contexts(root,arm,site,month,kit)
    confidence = (q*(t==p[:,None])).sum(axis=1)
    groups,span,menus = kit.expected.thresholds(c,confidence)
    risk = Risk(c,p,t,q,.9)
    candidates = kit.expected.options(risk,menus,groups,THRESHOLDS)
    additive = solve(risk,groups,THRESHOLDS,span,seconds=12.,use_gross=True)
    available = [r for k,r in candidates.items() if k.endswith('_fine') and r is not None]
    if additive.review is not None:
        available.append(additive.review)
    incumbent = min(available,key=lambda r:(r.sum(),*risk.metrics(r)[:2]),default=None)
    joint = (solve(risk,groups,THRESHOLDS,span,seconds=12.,incumbent=incumbent)
             if risk.buckets else additive)
    common = dict(arm=arm,site=site,month=month,n=len(c),success=.9)
    methods = [(method,candidates[method],None) for method in ('confidence_fine','money_fine')]
    methods.extend([('additive',additive.review,additive),('signed_joint',joint.review,joint)])
    results = []
    for method,r,info in methods:
        fields = kit.expected.measure(method,r,risk,info)
        if info is None:
            fields['status'] = 'qualifies' if r is not None else 'no_qualifying_menu'
        if r is not None:
            net,gross,value = risk.metrics(r)
            assert net<=5.+TOL and gross<=8.+TOL and value>=40.-TOL
            assert all(abs(r[g].sum()-len(g)*r.sum()/len(r))<=1.+TOL for g in groups)
        results.append((common | fields,r))
    return results


def rankings_task(task):
    benchmark, root, arm, site, month = task
    kit = load_rusko(benchmark).benchmark(benchmark)
    from quantile_review import deciles,menu_ranking

    _,c,p,t,q = contexts(root,arm,site,month,kit)
    confidence = (q*(t==p[:,None])).sum(axis=1)
    counts = [round(len(c)*(1.-share)) for share in REVIEW_SHARES]
    groups = deciles(c)
    result = []
    for label, scores in [('confidence',confidence),('money',-np.abs(c)*(1-confidence))]:
        for share,work in zip(REVIEW_SHARES,menu_ranking(scores,groups,counts),strict=True):
            result.append((dict(arm=arm,site=site,month=month,n=len(c),share=share,
                                method=label,cap=1,work=int(work.sum())),work))
    return result


def save_partial(out, label, outputs):
    rows, rosters = [], {}
    for batch in outputs:
        for row,roster in batch:
            parts = [row[k] for k in ('arm','site','month','method')]
            parts.extend(row[k] for k in ('cap','share') if k in row)
            key = '-'.join(str(p) for p in parts)
            row['key'] = key
            rows.append(row)
            if roster is not None:
                rosters[key] = roster
        pd.DataFrame(rows).to_csv(out/f'{label}-forecast.csv',index=False,float_format='%.12g')
        np.savez_compressed(out/f'{label}-rosters.npz',**rosters)


def freeze(benchmark, root, sites, arms, jobs):
    out = root/'results'
    cohort = [(benchmark,root,arm,site,m) for arm in arms for site in sites
              for m in (MONTHS if site!='rusko' else range(1,12))]
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        capped = pool.map(cap_task,[(*part,k,35.) for part in cohort for k in (1,3)])
        expected = pool.map(expected_task,[t for t in cohort if t[2]!='recurrence_fixed'])
        rankings = pool.map(rankings_task,[t for t in cohort if t[2]!='recurrence_fixed'])
        for label, results in [('capped',capped),('expected',expected),('rankings',rankings)]:
            save_partial(out,label,results)
    seal(root)


def seal(root):
    out = root/'results'
    inputs = [p for p in sorted((root/'choices').rglob('*')) if p.is_file()]
    inputs.extend(sorted(out.glob('*-forecast.csv')))
    inputs.extend(sorted(out.glob('*-rosters.npz')))
    inputs.extend((root/'fitting.csv',root/'source-counts.csv'))
    inputs.extend((HERE/'protocol.md',HERE/'locked-utc.txt',HERE/'sources.csv',
                   HERE/'forecast.py',HERE/'replay_holdout.py'))
    with (out/'seal.sha256').open('w') as file:
        for p in inputs:
            # Design files live alongside the driver even when the cache is elsewhere.
            path = p.relative_to(root) if p.is_relative_to(root) else f'design/{p.name}'
            print(sha256(p.read_bytes()).hexdigest(),path,sep='  ',file=file)


def verify_seal(root):
    proof = root/'results/seal.sha256'
    for line in proof.read_text().splitlines():
        fingerprint,key = line.split(maxsplit=1)
        path = HERE/Path(key).name if key.startswith('design/') else root/key
        if sha256(path.read_bytes()).hexdigest()!=fingerprint:
            raise ValueError(f'Frozen inputs changed: {path}')


def retry(benchmark,root,jobs):
    verify_seal(root)
    out = root/'results'
    forecast = pd.read_csv(out/'capped-forecast.csv')
    keys = ['site','month','cap']
    selected = forecast.query('arm == "recurrence"')
    signed = selected.query('method == "capped_path" and status == "bounded"')
    additive = selected.query('method == "additive"')[keys+['status','lower']]
    table = signed.merge(additive,on=keys,suffixes=('','_add'),validate='one_to_one')
    priority = []
    for row in table.to_dict('records'):
        comparison = (row['n']-round(.2*row['n'])+1 if row['status_add']=='infeasible'
                      else row['lower_add'])
        if np.isfinite(comparison) and row['lower']<comparison:
            priority.append((row['cap'],-(comparison-row['lower'])/row['n'],
                             row['site'],row['month']))
    chosen = sorted(priority)[:4]
    if not chosen:
        print('No recurrence arm with an indicated open gap to the additive certificate.',flush=True)
        return
    print('Prioritized forecast-only retries',chosen,flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        save_partial(out,'retry',pool.map(cap_task,[
            (benchmark,root,'recurrence',site,month,k,90.) for k,_,site,month in chosen]))
    seal(root)


def acceptable(nums):
    net,gross,value = nums
    return bool(net<=5.+TOL and gross<=8.+TOL and value>=40.-TOL)


def actual_oracle(c,p,truth,r,k):
    from guarded import Oracle

    oracle = Oracle(c,p,truth)
    return (oracle.net_cut(r,k)[0],oracle.gross_cut(r,k)[0],
            100*np.abs(c[~r]).sum()/np.abs(c).sum())


def forecast_quality(c,p,t,q,truth):
    prob = (q*(t==truth[:,None])).sum(axis=1)
    loss = -np.log(np.maximum(prob,1e-12))
    mis = p!=truth
    return dict(n=len(c),mae=float(np.mean(np.abs(p-truth))),accuracy=float(1-np.mean(mis)),
                gross_mismatch_pct=float(100*np.abs(c[mis]).sum()/np.abs(c).sum()),
                log_loss=float(loss.mean()),weighted_log_loss=float(np.average(loss,weights=capped_weights(c))),
                brier=float((np.square(q).sum(axis=1)+1.-2.*prob).mean()),
                out_of_support=int(np.count_nonzero((t!=truth[:,None]).all(axis=1))))


def run_quality(benchmark,root,sites,arms,label):
    kit = load_rusko(benchmark).benchmark(benchmark)
    rows = []
    for site in sites:
        observed = np.load(root/'labels'/f'{site}-evaluation.npy')
        for arm in arms:
            for month in (range(1,12) if site=='rusko' else MONTHS):
                take,c,p,t,q = contexts(root,arm,site,month,kit)
                rows.append(dict(site=site,month=month,arm=arm,
                                 **forecast_quality(c,p,t,q,observed[take])))
    pd.DataFrame(rows).to_csv(root/f'{label}-quality.csv',index=False,float_format='%.12g')


def evaluate(benchmark, root):
    verify_seal(root)
    kit = load_rusko(benchmark).benchmark(benchmark)
    import replay as earlier

    out = root/'results'
    for label in ('capped','retry','expected','rankings'):
        path = out/f'{label}-forecast.csv'
        if not path.exists():
            continue
        forecast = pd.read_csv(path).to_dict('records')
        archive = {}
        with np.load(out/f'{label}-rosters.npz') as rosters:
            for row in forecast:
                if row['key'] not in rosters:
                    continue
                site,month,arm = row['site'],row['month'],row['arm']
                if site not in archive:
                    archive[site] = np.load(root/'labels'/f'{site}-evaluation.npy')
                r = rosters[row['key']]
                take,c,p,_,_ = contexts(root,arm,site,month,kit)
                observed = archive[site][take]
                assert int(r.sum())==row['reviews' if label=='expected' else 'work']
                if label=='expected':
                    nums = earlier.cash_metrics(c,p,observed,~r,.9)
                else:
                    nums = actual_oracle(c,p,observed,r,row['cap'])
                row.update(archive_net=nums[0],archive_gross=nums[1],archive_value=nums[2],
                           archive_pass=acceptable(nums))
        pd.DataFrame(forecast).to_csv(out/f'{label}-evaluation.csv',index=False,float_format='%.12g')
    run_quality(benchmark,root,SITES,ARMS,'holdout')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('develop','freeze','retry','evaluate'))
    p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--jobs',type=int,default=2)
    args = p.parse_args()
    benchmark = args.benchmark.resolve()
    if args.stage=='freeze':
        freeze(benchmark,args.root,SITES,ARMS,args.jobs)
    elif args.stage=='retry':
        retry(benchmark,args.root,args.jobs)
    elif args.stage=='evaluate':
        evaluate(benchmark,args.root)
    else:
        run_quality(benchmark,args.root,('rusko',),ARMS,'dev')


if __name__=='__main__':
    main()
