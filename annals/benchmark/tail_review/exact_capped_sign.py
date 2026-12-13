"""Exact shared-sign capacity formulation for small finite risk instances."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def take_tail_unknown(states,prob,review,k,alpha):
    """Reference LP that enumerates joint truth and chooses worst failures."""
    y=np.asarray(list(product(*(range(len(x)) for x in states))))
    m=len(y)
    inspected=np.flatnonzero(review)
    options=[np.asarray(u,dtype=bool) for u in product((0,1),repeat=len(inspected)) if sum(u)<=k]
    risk=np.zeros(m)
    for f in options:
        active=~review
        active[inspected]=f
        vec=sum((v[y[:,j]] for j,v in enumerate(states) if active[j]),
                np.zeros((m,states[0].shape[1])))
        risk=np.maximum(risk,np.abs(vec).sum(axis=1))
    rows=[np.r_[np.ones(m),np.zeros(m)],np.r_[np.zeros(m),np.ones(m)]]
    rhs=[1.,alpha]
    for i,p in enumerate(prob):
        for z,mass in enumerate(p):
            rows.append(np.r_[y[:,i]==z,np.zeros(m)])
            rhs.append(mass)
    eye=np.eye(m)
    o=linprog(np.r_[np.zeros(m),-risk/alpha],A_eq=rows,b_eq=rhs,
              A_ub=np.c_[-eye,eye],b_ub=np.zeros(m),bounds=(0,None),method='highs')
    assert o.success
    return -o.fun


def shared_capacity(states,prob,review,k,alpha):
    """Optimize case couplings after assigning the common capacity by sign."""
    b=states[0].shape[1]
    sign=np.r_[np.zeros((1,b)),np.asarray(list(product((-1,1),repeat=b)))]
    b=len(sign)
    all_cost=[0.]*b
    rows=[]
    rhs=[]
    capacity=[[(j,-float(k))] for j in range(b)]
    shift=b
    rows.append([(j,1.) for j in range(b)])
    rhs.append(1.)
    rows.append([(0,1.)])
    rhs.append(1.-alpha)
    for v,p,r in zip(states,prob,review):
        h=2 if r else 1
        case=shift+np.arange(b*len(v)*h).reshape(b,len(v),h)
        price=-(sign@v.T)/alpha
        all_cost.extend(np.stack([np.zeros_like(price),price],axis=2).ravel() if r else price.ravel())
        for j in range(b):
            rows.append([(int(i),1.) for i in case[j].ravel()]+[(j,-1.)])
            rhs.append(0.)
            if r:
                capacity[j].extend((int(i),1.) for i in case[j,:,1])
        for j,mass in enumerate(p):
            rows.append([(int(i),1.) for i in case[:,j,:].ravel()])
            rhs.append(mass)
        shift+=case.size

    def matrix(table):
        r=np.repeat(np.arange(len(table)),[len(row) for row in table])
        c=np.array([c for row in table for c,_ in row],dtype=int)
        val=np.array([v for row in table for _,v in row])
        return coo_matrix((val,(r,c)),shape=(len(table),shift)).tocsc()

    o=linprog(all_cost,A_eq=matrix(rows),b_eq=rhs,A_ub=matrix(capacity),
              b_ub=np.zeros(b),bounds=(0,None),method='highs')
    assert o.success
    return -o.fun


def verify():
    rng=np.random.default_rng(4926)
    for _ in range(65):
        n=int(rng.integers(2,5))
        review=rng.random(n)<.6
        states=[]
        probability=[]
        for i in range(n):
            v=np.zeros((3,3))
            src=int(rng.integers(0,3))
            w=int(rng.integers(1,5))*rng.choice((-1,1))
            alternatives=[j for j in range(3) if j!=src]
            for j,k in enumerate(alternatives,1):
                v[j,[src,k]]=[w,-w]
            states.append(v)
            probability.append(rng.dirichlet(np.ones(3)))
        alpha=float(rng.choice((.1,.4,1.)))
        k=int(rng.integers(0,3))
        a=take_tail_unknown(states,probability,review,k,alpha)
        b=shared_capacity(states,probability,review,k,alpha)
        assert abs(a-b)<1e-7,(a,b)
    print('65 exact joint truth, failure count and tail LP comparisons passed.')


if __name__=='__main__':
    verify()
