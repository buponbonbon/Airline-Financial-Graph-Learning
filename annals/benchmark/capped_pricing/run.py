"""Freeze forecast-based rosters before evaluating recorded reference months."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from pricing import Master, Result, Risk, cases, load_compiled
from forecast_guard import BoundsModel
from panel_inputs import arguments, panel
from guarded import Oracle
from anchored import evaluate as check_anchored, potentials, search
from memory_safe import relaxation
from quantile_review import menu_ranking


def get_inputs(path,site,month):
    with np.load(path/f'{site}-choices.npz') as d:
        picked=d['month']==month
        c,p,t,q=[d[key][picked] for key in ('cents','proposal','targets','posterior')]
    return picked,c,p,t,q


def job(task):
    directory,site,month,net,cap,seconds,short,anchored,open_floor,quarter=task
    _,money,proposals,targets,post=get_inputs(directory,site,month)
    common=Risk(money,proposals,targets,post,1.)
    thresholds=net,8.,40.
    core=dict(site=site,month=month,n=len(money),cap=cap,net=net)
    span=(0,len(money)-round(.2*len(money))) if open_floor else None
    records=[]
    options=[]
    safe=quarter and len(money)>9000
    for additive in (True,False):
        base=BoundsModel(common,cap,additive,thresholds,span=span)
        lower,roster,status=base.solve(.001 if safe else short)
        if safe:
            lower,status=relaxation(base)
            if status=='lp_infeasible' and roster is not None:
                raise ArithmeticError('A feasible menu passed an infeasible relaxation')
        label='additive' if additive else 'separate_signed'
        row=core|dict(method=label,status=status,lower=lower)
        if roster is not None:
            value=base.evaluate(roster)
            row.update(work=int(roster.sum()),forecast_net=value[0],forecast_gross=value[1],auto_value=value[2])
            options.append(roster)
        records.append((row,roster))
    incumbent=min(options,key=lambda r:r.sum(),default=None)
    s=cases(money,proposals,targets,post,load_compiled())
    new=Master(s,common,cap,thresholds,span=span)
    if incumbent is not None and not new.simple_feasible(incumbent):
        raise ArithmeticError('Baseline incumbent violates the new master’s common constraints')
    if safe:
        u=None
        if incumbent is not None:
            u=min(new.simple_risk(incumbent)[0],check_anchored(new,incumbent,potentials(new,incumbent)))
        found=Result(new.span[0],incumbent,u,'restricted_memory',0)
    else:
        found=new.solve(seconds,incumbent)
    row=core|dict(method='capped_path',status=found.status,lower=found.lower,rounds=found.rounds)
    if found.roster is not None:
        _,g,v=new.simple_risk(found.roster)
        row.update(work=int(found.roster.sum()),forecast_net=found.upper_risk,forecast_gross=g,auto_value=v)
    records.append((row,found.roster))
    if anchored:
        selected=found.roster
        upper=found.upper_risk
        if selected is None or selected.sum()>new.span[0]:
            candidates=[]
            if selected is not None:
                candidates.append(selected)
            else:
                counts=sorted({len(money)-round(len(money)*q) for q in np.linspace(.2,.8,25)})
                for scores in (-s.cost,1.-new.delta):
                    for r in menu_ranking(scores,new.groups,counts):
                        net_old,gross_old,auto_value=new.simple_risk(r)
                        if gross_old<=8.+1e-7 and auto_value>=40.-1e-7:
                            candidates.append(r)
                candidates.sort(key=lambda r:(new.simple_risk(r)[0],r.sum()))
            if candidates:
                trial=search(new,candidates[0],seconds*.55)
                r=trial.result.roster
                if r is not None and (selected is None or r.sum()<selected.sum()):
                    selected,upper=r,trial.issued_bound
        row=core|dict(method='anchored_path',status='feasible' if selected is not None else 'unresolved',lower=None)
        if selected is not None:
            _,g,v=new.simple_risk(selected)
            row.update(work=int(selected.sum()),forecast_net=upper,forecast_gross=g,auto_value=v)
        records.append((row,selected))
    print(site,month,net,cap,[(r['method'],r['status'],r.get('work'),r['lower']) for r,_ in records],flush=True)
    return records


def sources(args):
    if args.quarter_cache:
        return {f.name.removesuffix('-choices.npz'):(directory,(1,))
                for directory in args.quarter_cache for f in sorted(directory.glob('*-choices.npz'))}
    if args.extension_cache:
        return {site:(args.extension_cache,range(1,12)) for site in ('sipoo','valkeakoski')}
    return panel(args)


def freeze(args):
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    tasks=[(directory,site,month,args.net,k,args.seconds,args.simple,args.anchored,args.open_floor,args.quarter_cache is not None)
           for site,(directory,months) in sources(args).items() for month in months
           for k in (1,3) if args.site is None or site==args.site]
    data=[]
    rosters={}
    with ProcessPoolExecutor(args.jobs) as pool:
        for rows in pool.map(job,tasks):
            for row,r in rows:
                key='-'.join(str(row[k]) for k in ('site','month','net','cap','method'))
                row['key']=key
                data.append(row)
                if r is not None:
                    rosters[key]=r
            pd.DataFrame(data).to_csv(folder/'forecast.csv',index=False,float_format='%.10g')
            np.savez_compressed(folder/'frozen.npz',**rosters)
    with (folder/'forecast.sha256').open('w') as digest:
        for f in ('forecast.csv','frozen.npz'):
            print(hashlib.sha256((folder/f).read_bytes()).hexdigest(),f,sep='  ',file=digest)


def evaluate(args):
    with (args.out/'forecast.sha256').open() as proof:
        for line in proof:
            code,f=line.split()
            assert hashlib.sha256((args.out/f).read_bytes()).hexdigest()==code
    inputs={s:path for s,(path,_) in sources(args).items()}
    rows=pd.read_csv(args.out/'forecast.csv').to_dict('records')
    with np.load(args.out/'frozen.npz') as work:
        for row in rows:
            if row['key'] not in work:
                continue
            site,month=row['site'],row['month']
            path=inputs[site]
            use,c,p,_,_=get_inputs(path,site,month)
            truth=np.load(path/f'{site}-evaluation.npy')[use]
            r=work[row['key']]
            assert int(r.sum())==row['work']
            actual=Oracle(c,p,truth)
            net=actual.net_cut(r,row['cap'])[0]
            gross=actual.gross_cut(r,row['cap'])[0]
            row.update(observed_net=net,observed_gross=gross,
                       observed_qualifies=bool(net<=row['net']+1e-7 and gross<=8.+1e-7))
    pd.DataFrame(rows).to_csv(args.out/'evaluation.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','evaluate'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--site')
    p.add_argument('--extension-cache',type=Path)
    p.add_argument('--quarter-cache',type=Path,nargs=2)
    p.add_argument('--anchored',action='store_true')
    p.add_argument('--open-floor',action='store_true')
    p.add_argument('--net',type=float,choices=(5.,10.),default=5.)
    p.add_argument('--seconds',type=float,default=25.)
    p.add_argument('--simple',type=float,default=12.)
    p.add_argument('--jobs',type=int,default=1)
    arguments(p)
    a=p.parse_args()
    (freeze if a.stage=='freeze' else evaluate)(a)
