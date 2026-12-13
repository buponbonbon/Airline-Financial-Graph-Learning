"""Distribution-free tail and failed-review thresholds for signed transfers."""

import argparse
from itertools import product
from pathlib import Path

from panel_inputs import arguments, panel as sources
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from quantile_review import deciles,menu_ranking
from replay import cash_metrics


def finite_tail(states,weights,alpha):
    """Direct LP over joint states and their selected tail submass."""
    scenarios=np.array(list(product(*(range(len(a)) for a in states))))
    m=len(scenarios)
    transfer=np.sum([a[scenarios[:,i]] for i,a in enumerate(states)],axis=0)
    losses=np.abs(transfer).sum(axis=1)
    rows=[np.r_[np.ones(m),np.zeros(m)],np.r_[np.zeros(m),np.ones(m)]]
    rhs=[1.,alpha]
    for i,q in enumerate(weights):
        for k in range(len(q)):
            rows.append(np.r_[scenarios[:,i]==k,np.zeros(m)])
            rhs.append(q[k])
    eye=np.eye(m)
    fit=linprog(np.r_[np.zeros(m),-losses/alpha],A_eq=np.asarray(rows),b_eq=rhs,
                A_ub=np.c_[-eye,eye],b_ub=np.zeros(m),bounds=(0,None),method='highs')
    assert fit.success,fit.message
    return -fit.fun


def sign_tail(states,weights,alpha):
    """Sign-law tail formulation with one inactive shared state."""
    bits=states[0].shape[1]
    signatures=np.r_[np.zeros((1,bits)),np.array(list(product((-1,1),repeat=bits)))]
    k=len(signatures)
    m=k*(1+sum(map(len,states)))
    rows=[]
    rhs=[]
    r=np.zeros(m)
    r[:k]=1
    rows.append(r)
    rhs.append(1.)
    r=np.zeros(m)
    r[0]=1
    rows.append(r)
    rhs.append(1.-alpha)
    cost=np.zeros(m)
    offset=k
    for transfer,mass in zip(states,weights):
        n=len(transfer)
        index=offset+np.arange(n*k).reshape(n,k)
        cost[index.ravel()]=-(transfer@signatures.T).ravel()/alpha
        for i,q in enumerate(mass):
            r=np.zeros(m)
            r[index[i]]=1
            rows.append(r)
            rhs.append(q)
        for j in range(k):
            r=np.zeros(m)
            r[index[:,j]]=1
            r[j]=-1
            rows.append(r)
            rhs.append(0.)
        offset+=n*k
    fit=linprog(cost,A_eq=csr_matrix(rows),b_eq=rhs,bounds=(0,None),method='highs')
    assert fit.success,fit.message
    return -fit.fun


def support_envelope(cents,proposal,truth,review):
    """Worst normalized loss at each hard cap on the count of failed reviews."""
    wrong=proposal!=truth
    months,positions=np.unique(np.r_[proposal[wrong],truth[wrong]],return_inverse=True)
    n=len(months)
    if not n:
        return np.zeros(1)
    amount=cents[wrong].astype(float)*(100/np.abs(cents).sum())
    selected=review[wrong]
    plus,minus=np.split(positions,2)
    graph=csr_matrix((np.ones(len(amount)),(plus,minus)),shape=(n,n))
    _,components=connected_components(graph,directed=False)
    envelope=np.zeros(1)
    for component in np.unique(components):
        buckets=np.flatnonzero(components==component)
        if len(buckets)>17:
            raise ValueError(f'Component with {len(buckets)} periods exceeds the exact cap.')
        belongs=components[plus]==component
        c=amount[belongs]
        inspected=selected[belongs]
        p=np.searchsorted(buckets,plus[belongs])
        t=np.searchsorted(buckets,minus[belongs])
        m=int(inspected.sum())
        fixed=np.bincount(p[~inspected],weights=c[~inspected],minlength=len(buckets))
        fixed-=np.bincount(t[~inspected],weights=c[~inspected],minlength=len(buckets))
        local=np.full(m+1,-np.inf)
        for begin in range(0,1<<len(buckets),128):
            ids=np.arange(begin,min(begin+128,1<<len(buckets)))
            signs=2*((ids[:,None]>>np.arange(len(buckets)))&1)-1
            base=signs@fixed
            reviewed=(signs[:,p[inspected]]-signs[:,t[inspected]])*c[inspected]
            sorted_positive=np.maximum(-np.sort(-reviewed,axis=1),0.)
            # Ascending sort of negated payoffs yields descending positive payoffs.
            cumulative=np.c_[base,base[:,None]+np.cumsum(sorted_positive,axis=1)]
            local=np.maximum(local,cumulative.max(axis=0))
        both=np.full(len(envelope)+len(local)-1,-np.inf)
        for i,r in enumerate(local):
            both[i:i+len(envelope)]=np.maximum(both[i:i+len(envelope)],r+envelope)
        envelope=both
    return envelope


def check():
    rng=np.random.default_rng(1629)
    for _ in range(80):
        n=int(rng.integers(2,5))
        states=[]
        weights=[]
        for i in range(n):
            a,b=rng.choice(3,2,replace=False)
            edge=np.zeros(3)
            edge[[a,b]]=[1,-1]
            states.append(np.r_[np.zeros((1,3)),rng.integers(1,8)*edge[None,:]])
            weights.append(rng.dirichlet(np.ones(2)))
        alpha=float(rng.choice((.07,.1,.25,.50,1.)))
        left=finite_tail(states,weights,alpha)
        right=sign_tail(states,weights,alpha)
        assert abs(left-right)<1e-7,(alpha,left,right)
    for _ in range(80):
        n=7
        cents=rng.integers(1,100,n)*rng.choice((-1,1),n)
        p=rng.integers(0,5,n)
        t=rng.integers(0,5,n)
        r=rng.uniform(size=n)>=.25
        exact=support_envelope(cents,p,t,r)
        possible=np.flatnonzero(r&(p!=t))
        enumerated=np.zeros(len(possible)+1)
        for state in product((False,True),repeat=len(possible)):
            kept=~r
            kept[possible]=state
            shift=np.bincount(p[kept],weights=cents[kept],minlength=5)-np.bincount(t[kept],weights=cents[kept],minlength=5)
            net=np.abs(shift).sum()*(100/np.abs(cents).sum())
            enumerated[sum(state)]=max(enumerated[sum(state)],net)
        assert np.allclose(exact,np.maximum.accumulate(enumerated)),(exact,enumerated)
    print('80 exact tail LP comparisons and 80 complete failure-envelope checks passed.')


def panel(options):
    for site,(folder,months) in sources(options).items():
        with np.load(folder/f'{site}-choices.npz') as data:
            groups=data['month']
            for m in months:
                use=groups==m
                c,p,t,q=(data[k][use] for k in ('cents','proposal','targets','posterior'))
                probability=(q*(t==p[:,None])).sum(axis=1)
                money=np.abs(c).astype(float)
                n=len(c)
                for method,score in [('confidence',probability),('monetary',-money*(1.-probability))]:
                    rosters=menu_ranking(score,deciles(c),[n-round(n*s) for s in (.20,.50,.80)])
                    chosen=list(rosters)
                    truth=np.load(folder/f'{site}-evaluation.npy')[use]
                    for share,review in zip((.20,.50,.80),chosen):
                        record=dict(site=site,month=m,n=n,ranking=method,review_share=share)
                        expectation,gross,value=cash_metrics(c,p,truth,~review,.9)
                        try:
                            curve=support_envelope(c,p,truth,review)
                            hit=np.flatnonzero(curve>5.+1e-8)
                            record.update(tail=float(curve[-1]),first_breach=int(hit[0]) if len(hit) else None,
                                          tail_status='exact')
                        except ValueError as ex:
                            record.update(tail_status=str(ex))
                        all_fail=cash_metrics(c,p,truth,np.ones(len(c),dtype=bool),1.)[0]
                        record.update(net_expected_bound=float(expectation),gross_expected=float(gross),
                                      auto_value=float(value),all_fail_net=float(all_fail))
                        yield record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--out',type=Path,default=Path('tail.csv'))
    arguments(p)
    args=p.parse_args()
    check()
    if args.evaluate:
        pd.DataFrame(panel(args)).to_csv(args.out,index=False,float_format='%.8g')
