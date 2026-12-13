"""Reference-informed finite-cut selection under a hard failed-review cap."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from panel_inputs import arguments, panel as sources
from time import monotonic
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'direct_roster')]
from quantile_review import deciles, menu_ranking
from tail import support_envelope


class Oracle:
    def __init__(self,amount,proposal,truth):
        self.weight=100*np.abs(amount)/np.abs(amount).sum()
        self.wrong=np.flatnonzero(proposal!=truth)
        self.gross=np.zeros(len(amount))
        self.gross[self.wrong]=self.weight[self.wrong]
        self.money=100*amount[self.wrong]/np.abs(amount).sum()
        month,idx=np.unique(np.r_[proposal[self.wrong],truth[self.wrong]],return_inverse=True)
        self.p,self.t=np.split(idx,2)
        self.b=len(month)
        if self.b>16:
            raise ValueError(f'Full common calendar has {self.b} periods')

    @staticmethod
    def active(coeff,r,k):
        available=np.flatnonzero(r&(coeff>0))
        order=np.argsort(-coeff[available],kind='stable')[:k]
        return available[order]

    def gross_cut(self,r,k):
        fail=self.active(self.gross,r,k)
        c=-self.gross.copy()
        c[fail]=0.
        offset=self.gross.sum()
        return float(offset+c@r),offset,c

    def net_cut(self,r,k):
        r0=r[self.wrong]
        best=-np.inf
        best_payoff=None
        for begin in range(0,1<<self.b,128):
            ids=np.arange(begin,min(begin+128,1<<self.b))
            signs=2*((ids[:,None]>>np.arange(self.b))&1)-1
            payoff=(signs[:,self.p]-signs[:,self.t])*self.money
            a=payoff[:,~r0].sum(axis=1)
            if k and r0.any():
                w=payoff[:,r0]
                start=max(0,w.shape[1]-k)
                a+=np.maximum(np.partition(w,start,axis=1)[:,start:],0.).sum(axis=1)
            i=int(a.argmax())
            if a[i]>best:
                best=float(a[i])
                best_payoff=payoff[i]
        fail=self.active(best_payoff,r0,k)
        c=np.zeros_like(self.gross)
        c[self.wrong]=-best_payoff
        c[self.wrong[fail]]=0.
        return best,float(best_payoff.sum()),c


def checked(oracle,r,k,gross,net,additive):
    c=[(oracle.gross_cut(r,k),min(gross,net/2) if additive else gross,'gross')]
    if not additive:
        c.append((oracle.net_cut(r,k),net,'net'))
    return c


def optimize(oracle,base,groups,k,additive,seconds=12.,incumbent=None):
    n=len(oracle.gross)
    net,gross,value=5.,8.,40.
    span=n-round(.8*n),n-round(.2*n)
    matrix=[np.ones(n),oracle.weight.copy()]
    low=[span[0],-np.inf]
    high=[span[1],100-value]
    for g in groups:
        coefficients=np.full(n,-len(g)/n)
        coefficients[g]+=1
        matrix.append(coefficients)
        low.append(-1.)
        high.append(1.)
    seen=set()
    lower=span[0]
    upper=None
    if incumbent is not None:
        target=int(incumbent.sum())
        feasible=(span[0]<=target<=span[1] and oracle.weight@incumbent<=60.+1e-8
                  and all(abs(incumbent[g].sum()-len(g)*target/n)<=1.+1e-8 for g in groups)
                  and all(z[0]<=cap+1e-8 for z,cap,_ in checked(oracle,incumbent,k,gross,net,additive)))
        if not feasible:
            raise ValueError('Incumbent does not pass the requested certificate.')
        upper=target

    def add(cuts):
        count=0
        for (actual,offset,coef),cap,kind in cuts:
            if actual<=cap+1e-8:
                continue
            key=kind,offset,coef.tobytes()
            if key not in seen:
                matrix.append(coef)
                low.append(-np.inf)
                high.append(cap-offset+1e-9)
                seen.add(key)
                count+=1
        return count

    menu=list(menu_ranking(-oracle.gross,groups,base))
    for r in menu:
        if upper is not None and r.sum()>=upper:
            break
        if oracle.weight@r<=high[1]+1e-8:
            result=checked(oracle,r,k,gross,net,additive)
            if all(z[0]<=cap+1e-8 for z,cap,_ in result):
                upper=int(r.sum())
                break
            add(result)
    start=monotonic()
    for _ in range(60):
        if upper is not None and upper<=lower:
            return upper,upper,'optimal',len(seen)
        if upper is not None:
            high[0]=upper-1
        left=seconds-(monotonic()-start)
        if left<=.002:
            break
        sol=milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
                  constraints=LinearConstraint(csr_matrix(matrix),low,high),
                  options={'time_limit':min(30. if seconds>60. else 5.,left),'mip_rel_gap':0.})
        if sol.status==2:
            if upper is None:
                return None,None,'infeasible',len(seen)
            return upper,upper,'optimal',len(seen)
        dual=getattr(sol,'mip_dual_bound',None)
        if dual is not None and np.isfinite(dual):
            lower=max(lower,int(np.ceil(dual-1e-7)))
        if sol.x is None:
            break
        r=sol.x>.5
        result=checked(oracle,r,k,gross,net,additive)
        if all(z[0]<=cap+1e-8 for z,cap,_ in result):
            upper=int(r.sum())
        elif not add(result):
            break
    return lower,upper,'unresolved',len(seen)


def batch(job):
    path,site,m=job
    d=np.load(path/f'{site}-choices.npz')
    use=d['month']==m
    c,p=(d[k][use] for k in ('cents','proposal'))
    t=np.load(path/f'{site}-evaluation.npy')[use]
    n=len(c)
    groups=deciles(c)
    sizes=sorted(set(n-round(n*r) for r in np.linspace(.20,.80,13)),reverse=True)
    outcomes=[]
    try:
        oracle=Oracle(c,p,t)
    except ValueError as err:
        return [dict(site=site,month=m,n=n,status=str(err))]
    for k in (0,1,3):
        for add in (True,False):
            lo,hi,status,cuts=optimize(oracle,sizes,groups,k,add)
            outcomes.append(dict(site=site,month=m,n=n,failure_budget=k,model='additive' if add else 'signed',
                                 lower=lo,upper=hi,status=status,cuts=cuts))
    print(site,m,[(x['failure_budget'],x['model'],x['upper'],x['status']) for x in outcomes],flush=True)
    return outcomes


def verify():
    rng=np.random.default_rng(1815)
    for _ in range(90):
        c=rng.integers(1,350,8)*rng.choice((-1,1),8)
        p=rng.integers(0,5,8)
        t=rng.integers(0,5,8)
        o=Oracle(c,p,t)
        r=rng.random(8)<.6
        expected=support_envelope(c,p,t,r)
        for k in (0,1,3):
            v,const,slope=o.net_cut(r,k)
            assert abs(v-expected[min(k,len(expected)-1)])<1e-7
            assert abs(v-(const+slope@r))<1e-7
            r2=rng.random(8)<.45
            curve=support_envelope(c,p,t,r2)
            assert const+slope@r2<=curve[min(k,len(curve)-1)]+1e-7
    print('270 exact hard-budget separations and cross-roster cuts verified.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--out',type=Path,default=Path('guarded.csv'))
    arguments(p)
    a=p.parse_args()
    verify()
    if not a.evaluate:
        return
    jobs=[(path,site,m) for site,(path,months) in sources(a).items() for m in months]
    data=[]
    with ProcessPoolExecutor(a.jobs) as pool:
        for group in pool.map(batch,jobs):
            data.extend(group)
            pd.DataFrame(data).to_csv(a.out,index=False)


if __name__=='__main__':
    main()
