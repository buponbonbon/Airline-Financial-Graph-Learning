"""Compress one-destination residuals by signed edge, exactly at fixed marginals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.sparse.csgraph import connected_components

BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH/'exact_workload'),str(BENCH/'direct_roster')]
from quantile_review import Risk, deciles, solve
from witness_cuts import Cut, solve_lower


class Component:
    def __init__(self, edges, bits):
        if bits > 16:
            raise ValueError(f'Connected reference support has {bits} periods')
        m=len(edges)
        self.states=s=1<<bits
        self.edges=m
        signs=(np.arange(s)[:,None]>>np.arange(bits))&1
        signed=(signs[:,edges[:,0]]-signs[:,edges[:,1]]).T
        self.positive=(signed>0).astype(float)
        self.negative=(signed<0).astype(float)
        zero=csr_matrix((m,m))
        identity=eye(m,format='csr')
        self.inequalities=vstack((
            hstack((-csr_matrix(self.positive),identity,zero)),
            hstack((csr_matrix(self.negative),zero,-identity))),format='csr')
        self.equality=csr_matrix(np.r_[np.ones(s),np.zeros(2*m)][None,:])

    def law(self, fixed, reviewed, keep, seconds):
        c=np.r_[-fixed@(self.positive-self.negative),-reviewed,reviewed]
        fit=linprog(c,A_ub=self.inequalities,
               b_ub=np.r_[np.zeros(self.edges),np.full(self.edges,1-keep)],
               A_eq=self.equality,b_eq=[1.],bounds=[(0,1)]*self.states+
               [(0,keep)]*self.edges+[(0,1)]*self.edges,method='highs',
               options={'time_limit':seconds,'dual_feasibility_tolerance':1e-9,
                        'primal_feasibility_tolerance':1e-9})
        if not fit.success:
            return None
        mass=fit.x[:self.states]
        cp,cm=self.positive@mass,self.negative@mass
        no_review=cp-cm
        review=np.minimum(keep,cp)-np.maximum(0.,keep+cm-1)
        return no_review,review


class EdgeOracle:
    def __init__(self,cents,proposal,truth):
        periods,positions=np.unique(np.r_[proposal,truth],return_inverse=True)
        self.bits=len(periods)
        self.pos,ref=np.split(positions,2)
        self.n=len(cents)
        self.mass=np.zeros((self.n,self.bits))
        wrong=self.pos!=ref
        self.mass[np.flatnonzero(wrong),ref[wrong]]=1.
        plus=np.where(cents>=0,self.pos,ref)
        minus=np.where(cents>=0,ref,self.pos)
        self.cases=np.flatnonzero(wrong)
        es,inverse=np.unique(np.c_[plus[wrong],minus[wrong]],axis=0,return_inverse=True)
        self.edge_idx=inverse
        self.weights=200*np.abs(cents[wrong]).astype(float)/np.abs(cents).sum()
        self.total=np.bincount(inverse,weights=self.weights,minlength=len(es))
        graph=csr_matrix((np.ones(len(es)),(es[:,0],es[:,1])),shape=(self.bits,self.bits))
        _,ids=connected_components(graph,directed=False)
        self.parts=[]
        for block in np.unique(ids):
            members=np.flatnonzero(ids==block)
            edges=np.flatnonzero(ids[es[:,0]]==block)
            if len(edges):
                self.parts.append((edges,Component(np.searchsorted(members,es[edges]),len(members))))

    def evaluate(self, review, success, seconds=12.):
        start=monotonic()
        reviewed=np.bincount(self.edge_idx,weights=self.weights*review[self.cases],minlength=len(self.total))
        fixed=self.total-reviewed
        pay=np.zeros((2,len(self.total)))
        for idx,part in self.parts:
            law=part.law(fixed[idx],reviewed[idx],1-success,max(.01,seconds-(monotonic()-start)))
            if law is None:
                return None,None
            pay[:,idx]=law
        worst=float(fixed@pay[0]+reviewed@pay[1])
        slopes=np.zeros(self.n)
        slopes[self.cases]=self.weights*(pay[1]-pay[0])[self.edge_idx]
        # Subtract a numerical safety margin from the affine lower bound.
        return worst,Cut(float(self.total@pay[0])-1e-8,slopes)


def analyze(job):
    path,months,profiles=job
    with np.load(path) as cache:
        mask=np.isin(cache['month'],months)
        cents,proposal=(cache[key][mask] for key in ('cents','proposal'))
    truth=np.load(path.with_name(path.name.replace('-choices.npz','-evaluation.npy')))[mask]
    network=EdgeOracle(cents,proposal,truth)
    groups=deciles(cents)
    n=len(cents)
    span=n-round(.8*n),n-round(.2*n)
    out=[]
    for success,net in profiles:
        start=monotonic()
        caps=net,8.,40.
        risk=Risk(cents,proposal,truth[:,None],np.ones((n,1)),success)
        base=solve(risk,groups,caps,span,seconds=12.,use_gross=True)
        sep=solve(risk,groups,caps,span,seconds=12.,incumbent=base.review)
        best=sep.review
        floor=span[0]
        state='unresolved'
        cuts=[]
        for _ in range(25):
            elapsed=monotonic()-start
            if elapsed>100:
                break
            if best is not None and best.sum()<=floor:
                state='optimal'
                break
            k=None if best is None else int(best.sum())-1
            trial,lb,code=solve_lower(cents,risk,network,cuts,max_count=k,net=net,
                        seconds=min(17.,100-elapsed),initial_span=span)
            if code=='infeasible':
                state='infeasible' if best is None else 'optimal'
                break
            floor=max(floor,lb)
            if trial is None:
                break
            value,cut=network.evaluate(trial,success)
            if value is None:
                break
            if value<=net+1e-8:
                best=trial
            else:
                cuts.append(cut)
        if state=='optimal':
            floor=int(best.sum())
        count=lambda s: None if s is None else int(s.sum())
        out.append(dict(cohort=path.name.removesuffix('-choices.npz'),origins='-'.join(map(str,months)),n=n,
               correction=success,net_cap=net,edges=len(network.total),max_component=max((c.states.bit_length()-1 for _,c in network.parts),default=0),
               additive=count(base.review),additive_lower=base.minimum,additive_status=base.status,
               bucket=count(sep.review),bucket_status=sep.status,network=count(best),network_lower=floor if state!='infeasible' else None,
               network_status=state,cuts=len(cuts),seconds=monotonic()-start))
    for item in out:
        print(item,flush=True)
    return out


def verify():
    from joint_exact import Instance, Support
    rng=np.random.default_rng(20261210)
    for _ in range(70):
        n=8
        cents=rng.integers(1,700,n)*rng.choice((-1,1),n)
        proposal=rng.integers(0,4,n)
        truth=rng.integers(0,4,n)
        choices=tuple(np.array([t]) if t!=p else np.empty(0,dtype=int) for t,p in zip(truth,proposal))
        oracle=Support(Instance(cents,proposal,choices,tuple(np.ones(len(t)) for t in choices)))
        compact=EdgeOracle(cents,proposal,truth)
        roster=rng.uniform(size=n)<.5
        p=float(rng.uniform())
        actual,cut=compact.evaluate(roster,p)
        target=oracle.exhaustive(roster,p)
        assert abs(actual-target)<1e-7 and abs(actual-cut.value(roster))<1e-7
        for _ in range(5):
            other=rng.uniform(size=n)<.5
            assert cut.value(other)<=oracle.exhaustive(other,p)+1e-7
    print('70 exact evaluations and 350 cross-roster cut checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quarter',type=Path)
    p.add_argument('--out',type=Path,default=Path('hindsight-quarter.csv'))
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    if args.quarter is None:
        verify()
    else:
        profiles=[(.9,5.),(.9,10.),(1.,5.)]
        jobs=[(path,(1,),profiles) for path in sorted(args.quarter.glob('*-choices.npz'))]
        rows=[]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for group in pool.map(analyze,jobs):
                rows.extend(group)
                pd.DataFrame(rows).to_csv(args.out,index=False,float_format='%.8g')
