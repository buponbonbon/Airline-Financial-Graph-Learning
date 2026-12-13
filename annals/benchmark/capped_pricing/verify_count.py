"""Check exact pricing, the fixed-roster risk, and minimum workload."""
from itertools import combinations,product

import numpy as np
from scipy.optimize import linprog

from pricing import Master,Risk,cases,load_compiled


def joint(s,r,cap):
    seq=np.array(list(product(*s.states_with_zero)))
    membership=(seq[:,:,None]==np.arange(s.states)).any(axis=1)
    trials=[]
    reviewed=np.flatnonzero(r)
    for k in range(min(cap,len(reviewed))+1):
        for subset in combinations(reviewed,k):
            active=~r.copy()
            active[list(subset)]=True
            m=(seq[:,active,None]==np.arange(s.states)).any(axis=1)
            trials.append(np.abs(m@s.transfers).sum(axis=1))
    return membership,np.max(trials,axis=0)


def instance(rng,n,bridge):
    p=rng.integers(0,6,n)
    bank=np.column_stack((p,(p+1)%6,(p-1)%6))
    q=rng.dirichlet([2.,1.,1.],n)
    a=rng.integers(1,15,n)*rng.choice([1,-1],n)
    return cases(a,p,bank,q,bridge),Risk(a,p,bank,q,1.)


def risk_lp(s,r,cap):
    m,loss=joint(s,r,cap)
    fit=linprog(-loss,A_eq=np.r_[np.ones((1,len(loss))),m.T],b_eq=np.r_[1,s.q],
                bounds=(0,None),method='highs')
    assert fit.success
    return -fit.fun


def verify():
    bridge=load_compiled()
    rng=np.random.default_rng(7552580)
    for step in range(110):
        n=5 if step<70 else 6
        s,risk=instance(rng,n,bridge)
        roster=rng.uniform(size=n)>.45
        c=step%4
        prices=rng.uniform(-1.3,1.5,len(s.q))
        m,loss=joint(s,roster,c)
        maximum=float(np.max(loss-m@prices))
        *_,priced=s.separate_capped(prices,roster,c)
        assert abs(priced-maximum)<1e-7,(priced,maximum)
    for step in range(20):
        s,risk=instance(rng,6,bridge)
        cap=1 if step%2==0 else 3
        net=float(rng.uniform(35.,105.))
        model=Master(s,risk,cap,(net,100.,0.),groups=[],span=(0,s.n))
        valid=[]
        for r in product((False,True),repeat=s.n):
            rank=np.array(r)
            if risk_lp(s,rank,cap)<=net+1e-8:
                valid.append(int(rank.sum()))
        result=model.solve(30.)
        if valid:
            assert result.status.startswith('optimal'),result
            assert result.roster.sum()==result.lower==min(valid),(result,min(valid))
            assert risk_lp(s,result.roster,cap)<=result.upper_risk+1e-6
        else:
            assert result.status=='infeasible',(result,step)
    print('110 exhaustive prices and 20 full roster problems agree.',flush=True)


if __name__=='__main__':
    verify()
