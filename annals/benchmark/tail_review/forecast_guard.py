"""Optimize forecast-only hard-cap bounds and then replay archived outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from panel_inputs import arguments, panel as sources
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from guarded import Oracle, deciles, menu_ranking
from quantile_review import Risk


def fraction_top(weights,probabilities,k):
    order=np.argsort(-weights,kind='stable')
    if not len(order):
        return 0.
    available=probabilities[order]
    used=np.minimum(available,np.maximum(0.,k-np.r_[0.,available[:-1].cumsum()]))
    return float(weights[order]@used)


class BoundsModel:
    def __init__(self,risk,k,additive,thresholds=(5.,8.,40.),span=None):
        self.net_cap,self.gross_cap,self.value_floor=thresholds
        self.risk=risk
        self.n=n=risk.n
        self.k=k
        self.additive=additive
        self.groups=deciles(risk.absval)
        self.probability=risk.gross/risk.absval
        self.alt=np.flatnonzero(self.probability>0)
        self.buckets=[] if additive else risk.buckets
        self.theta=n
        self.slack=n+1+np.arange(len(self.alt))
        self.bidx=n+1+len(self.alt)+np.arange(len(self.buckets))
        self.width=n+1+len(self.alt)+len(self.buckets)
        self.span=span or (n-round(.8*n),n-round(.2*n))
        self.rows=[]
        self.lo=[]
        self.hi=[]
        self.added=set()
        ids=np.arange(n)
        self.add(ids,np.ones(n),*self.span)
        self.add(ids,risk.absval,hi=100.-self.value_floor)
        for group in self.groups:
            q=np.full(n,-len(group)/n)
            q[group]+=1.
            self.add(ids,q,-1.,1.)
        for i,s in zip(self.alt,self.slack):
            self.add([i,self.theta,s],[risk.gross[i],-self.probability[i],-1.],hi=0.)
        self.add(np.r_[ids,self.theta,self.slack],np.r_[-risk.gross,k,np.ones(len(self.slack))],
                 hi=(min(self.net_cap/2.,self.gross_cap) if additive else self.gross_cap)-risk.gross.sum())
        if not additive:
            self.add(np.r_[ids,self.theta,self.slack,self.bidx],
                     np.r_[-risk.linear_risk,2*k,np.full(len(self.slack),2.),np.ones(len(self.bidx))],
                     hi=self.net_cap-risk.linear_risk.sum())
            for j,b in enumerate(self.buckets):
                for value in (0.,1.,b.separation(np.zeros(n,dtype=bool))[1],
                              b.separation(np.ones(n,dtype=bool))[1]):
                    self.add_bucket(j,value)

    def add(self,columns,coefs,lo=-np.inf,hi=np.inf):
        self.rows.append((np.asarray(columns),np.asarray(coefs)))
        self.lo.append(lo)
        self.hi.append(hi)

    def add_bucket(self,j,threshold):
        if threshold is None or (j,threshold) in self.added:
            return False
        self.added.add((j,threshold))
        a,v=self.buckets[j].cut(threshold)
        useful=np.flatnonzero(v)
        self.add(np.r_[useful,self.bidx[j]],np.r_[v[useful],-1.],hi=-a)
        return True

    def evaluate(self,review):
        net,gross,value=self.risk.metrics(review)
        extra=fraction_top(self.risk.absval[review],self.probability[review],self.k)
        gross+=extra
        return np.array([2*gross if self.additive else net+2*extra,gross,value])

    def acceptable(self,r):
        k=int(r.sum())
        if not self.span[0]<=k<=self.span[1]:
            return False
        if any(abs(r[g].sum()-len(g)*k/self.n)>1.+1e-8 for g in self.groups):
            return False
        net,gross,value=self.evaluate(r)
        return net<=self.net_cap+1e-8 and gross<=self.gross_cap+1e-8 and value>=self.value_floor-1e-8

    def solve(self,seconds):
        start=monotonic()
        n=self.n
        objective=np.r_[np.ones(n),np.zeros(self.width-n)]
        executable=Bounds(0.,np.r_[np.ones(n),np.full(self.width-n,np.inf)])
        lower=self.span[0]
        best=None
        scores=(-self.risk.gross,1.-self.probability)
        if self.span==(n-round(.8*n),n-round(.2*n)):
            counts={n-round(n*r) for r in np.linspace(.2,.8,61)}
        else:
            counts={round(c) for c in np.linspace(self.span[0],self.span[1],61)}
        sizes=sorted(counts,reverse=True)
        for count,menus in zip(sizes,zip(*(menu_ranking(s,self.groups,sizes) for s in scores))):
            best=next((m for m in menus if self.acceptable(m)),None)
            if best is not None:
                break
        for _ in range(25):
            if best is not None and lower>=best.sum():
                return int(best.sum()),best,'optimal'
            if best is not None:
                self.hi[0]=int(best.sum())-1
            left=seconds-(monotonic()-start)
            if left<=.01:
                break
            row=np.repeat(np.arange(len(self.rows)),[len(x[0]) for x in self.rows])
            col=np.concatenate([x[0] for x in self.rows])
            coef=np.concatenate([x[1] for x in self.rows])
            A=coo_matrix((coef,(row,col)),shape=(len(self.rows),self.width)).tocsr()
            fit=milp(objective,integrality=objective,bounds=executable,
                     constraints=LinearConstraint(A,self.lo,self.hi),
                     options={'time_limit':left,'mip_rel_gap':0.})
            if fit.status==2:
                return (None,None,'infeasible') if best is None else (int(best.sum()),best,'optimal')
            bound=getattr(fit,'mip_dual_bound',None)
            if bound is not None and np.isfinite(bound):
                lower=max(lower,int(np.ceil(bound-1e-7)))
            if fit.x is None:
                break
            r=fit.x[:n]>.5
            if self.acceptable(r):
                best=r
                continue
            found=0
            for j,b in enumerate(self.buckets):
                value,threshold=b.separation(r)
                if value>fit.x[self.bidx[j]]+1e-8:
                    found+=self.add_bucket(j,threshold)
            if not found:
                break
        return lower,best,'bounded'


def run(job):
    directory,site,month,seconds=job
    with np.load(directory/f'{site}-choices.npz') as data:
        use=data['month']==month
        amounts,proposals,targets,posterior=[data[k][use] for k in ('cents','proposal','targets','posterior')]
    risk=Risk(amounts,proposals,targets,posterior,1.)
    records=[]
    for k in (1,3):
        for add in (True,False):
            model=BoundsModel(risk,k,add)
            lower,roster,status=model.solve(seconds)
            row=dict(site=site,month=month,k=k,n=risk.n,variant='additive' if add else 'signed_upper',
                     lower=lower,status=status)
            if roster is not None:
                net,gross,value=model.evaluate(roster)
                row.update(work=int(roster.sum()),predicted_net=net,predicted_gross=gross,value=value)
            records.append((row,roster))
    # The archive reference is inaccessible to the optimizer.
    truth=np.load(directory/f'{site}-evaluation.npy')[use]
    actual=Oracle(amounts,proposals,truth)
    output=[]
    for row,roster in records:
        if roster is not None:
            net=actual.net_cut(roster,row['k'])[0]
            gross=actual.gross_cut(roster,row['k'])[0]
            row.update(observed_net=net,observed_gross=gross,observed_pass=net<=5.+1e-8 and gross<=8.+1e-8)
        output.append(row)
    print(site,month,[(r['k'],r['variant'],r.get('work'),r['status'],r.get('observed_pass')) for r in output],flush=True)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=7.)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('forecast-guard.csv'))
    p.add_argument('--site')
    p.add_argument('--month',type=int)
    arguments(p)
    a=p.parse_args()
    jobs=[(directory,site,month,a.seconds)
          for site,(directory,months) in sources(a).items() for month in months
          if (a.site is None or site==a.site) and (a.month is None or month==a.month)]
    results=[]
    with ProcessPoolExecutor(a.jobs) as pool:
        for rows in pool.map(run,jobs):
            results.extend(rows)
            pd.DataFrame(results).to_csv(a.out,index=False,float_format='%.9g')
