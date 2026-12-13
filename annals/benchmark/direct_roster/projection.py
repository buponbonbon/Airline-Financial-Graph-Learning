"""Exact shared-sign coupling on a small block of period buckets."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from diagnose import gross_minimum
from quantile_review import Risk, deciles, base_constraints


def sign_transport(rows, time=8.):
    """Assign each projected state to a common random sign vector."""
    dimension = rows[0][0].shape[1]
    signs = np.array(list(product((-1,1),repeat=dimension)),dtype=float)
    k = len(signs)
    if triangle_attained(rows, signs):
        return sum(float(np.abs(state).sum(axis=1)@mass) for state,mass in rows)
    c = [0.]*k
    i,j,val,rhs = list(range(1))*k, list(range(k)), [1.]*k,[1.]
    for states,mass in rows:
        n=len(mass)
        if n == 1 and not np.any(states[0]):
            continue
        columns = len(c)+np.arange(n*k).reshape(n,k)
        objective = -states@signs.T
        c.extend(objective.ravel())
        i.extend(np.repeat(len(rhs)+np.arange(n),k))
        j.extend(columns.ravel())
        val.extend(np.ones(n*k))
        rhs.extend(mass)
        offset=len(rhs)+np.arange(k)
        i.extend(np.tile(offset,n))
        j.extend(columns.ravel())
        val.extend(np.ones(n*k))
        i.extend(offset)
        j.extend(np.arange(k))
        val.extend(-np.ones(k))
        rhs.extend(np.zeros(k))
    A=coo_matrix((val,(i,j)),shape=(len(rhs),len(c))).tocsc()
    solved=linprog(c,A_eq=A,b_eq=rhs,bounds=(0,None),
                   method="highs",options={"time_limit":time})
    return -solved.fun if solved.success else None


def triangle_attained(rows, signs):
    """Feasibility of a common sign law with no projected cancellation."""
    if len(signs)>64:
        return False
    mask_basis=np.left_shift(np.ones(len(signs),dtype=np.uint64),np.arange(len(signs),dtype=np.uint64))
    constraints={}
    all_signs=(1<<len(signs))-1
    for states,p in rows:
        allowed = ~np.any(states[:,None,:]*signs[None,:,:] < 0,axis=2)
        masks=allowed.astype(np.uint64)@mask_basis
        uniq, idx=np.unique(masks,return_inverse=True)
        masses=np.bincount(idx,weights=p)
        # A transportation plan with sign marginal gamma exists iff each
        # subset of states has total mass no greater than its neighbor mass.
        sets=[(0,0.)]
        for mask,mass in zip(uniq,masses):
            sets.extend((m|int(mask),q+mass) for m,q in list(sets))
        for mask,mass in sets:
            if mask!=all_signs and mass>constraints.get(mask,0.):
                constraints[mask]=mass
    if not constraints:
        return True
    matrix=np.array([[-float((mask>>i)&1) for i in range(len(signs))] for mask in constraints])
    feasible=linprog(np.zeros(len(signs)),A_ub=matrix,b_ub=-np.array(list(constraints.values())),
                      A_eq=np.ones((1,len(signs))),b_eq=[1.],bounds=(0,None),method="highs",
                      options={"primal_feasibility_tolerance":1e-9})
    return feasible.success


def project(cents, proposal, targets, probs, review, success, block, time=8.):
    weights=100*cents.astype(float)/np.abs(cents).sum()
    a=targets!=proposal[:,None]
    prob=probs*a*(1-success*review[:,None])
    rows=[]
    slots={b:i for i,b in enumerate(block)}
    for i, (src,ts,qs) in enumerate(zip(proposal,targets,prob)):
        mass={tuple(np.zeros(len(block),dtype=int)):max(0,1-qs.sum())}
        for t,q in zip(ts,qs):
            if q==0:
                continue
            v=np.zeros(len(block),dtype=int)
            if src in slots: v[slots[src]]=1
            if t in slots: v[slots[t]]=-1
            state=tuple(v)
            mass[state]=mass.get(state,0)+q
        selected=[(d,q) for d,q in mass.items() if q>0]
        if len(selected)==1 and not any(selected[0][0]):
            continue
        states,qs=zip(*selected)
        probability=np.array(qs)
        rows.append((weights[i]*np.asarray(states),probability/probability.sum()))
    return 0. if not rows else sign_transport(rows,time)


def rank_periods(proposal,targets,probs,cents):
    diff=(targets!=proposal[:,None])
    weighted = np.abs(cents[:,None])*probs*diff
    source_ids=np.broadcast_to(proposal[:,None],targets.shape)
    period,index=np.unique(np.r_[source_ids.ravel(),targets.ravel()],return_inverse=True)
    sums=np.bincount(index,weights=np.tile(weighted.ravel(),2))
    order=np.lexsort((period,-sums))
    return period[order],sums[order]


def calculate(cents,proposal,targets,prob,review,success,block,seconds=8.):
    net=Risk(cents,proposal,targets,prob,success)
    separate=net.metrics(review)[0]
    if not block:
        return separate,separate,0.
    in_block=sum(net.by_period[b].separation(review)[0] for b in block if b in net.by_period)
    exact=project(cents,proposal,targets,prob,review,success,block,seconds)
    if exact is None:
        return separate,None,None
    assert exact <= in_block+1e-5, (exact,in_block)
    return separate,max(0,separate-in_block+min(exact,in_block)),exact


def verify():
    from itertools import product
    from joint_exact import Instance,Support,as_bucket_input
    rng=np.random.default_rng(1384222)
    for case in range(30):
        n=6
        m=4
        cents=rng.integers(1,40,n)*rng.choice([-1,1],n)
        proposals=rng.integers(0,m,n)
        destinations=tuple(rng.choice(np.flatnonzero(np.arange(m)!=p),2,replace=False) for p in proposals)
        probs=tuple(rng.dirichlet([1,1,1])[1:] for _ in proposals)
        instance=Instance(cents,proposals,destinations,probs)
        review=rng.integers(0,2,n)
        targets,ps=as_bucket_input(instance)
        s=Support(instance)
        exact=s.exhaustive(review,.9)
        joined=project(cents,proposals,targets,ps,review,.9,tuple(range(m)))
        separately,combined,_=calculate(cents,proposals,targets,ps,review,.9,(0,1,2))
        assert abs(exact-joined)<1e-7, (exact,joined)
        assert exact<=combined+1e-7 and combined<=separately+1e-7
    print("30 full and partial block transport comparisons passed.")
