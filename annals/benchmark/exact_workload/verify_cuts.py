from itertools import product

import numpy as np

from witness_cuts import Problem, make_cut, solve_lower, Risk
from joint_exact import Instance, Support


def run():
    rng=np.random.default_rng(1210)
    valid=0
    anchored=0
    for j in range(55):
        n=4+(j%2)
        b=4
        cents=rng.choice([-1,1],n)*rng.integers(2,45,n)
        src=rng.integers(0,b,n)
        t=np.array([rng.choice(np.delete(np.arange(b),u),2,replace=False) for u in src])
        q=rng.dirichlet([1,1,3],size=n)[:,:2]
        p=Problem(cents,src,t,q)
        support=Support(Instance(cents,src,tuple(t),tuple(q)))
        masks=np.array(list(product((0,1),repeat=n)),dtype=bool)
        answer=np.asarray([support.exhaustive(r,.9) for r in masks])
        gamma=rng.dirichlet(np.ones(p.count))
        for top in (1,2):
            cut=make_cut(p,cents,gamma,top=top)
            assert all(cut.value(r)<=d+1e-7 for r,d in zip(masks,answer))
            valid += len(masks)
        r0=rng.choice(masks)
        checked=p.check(1-.9*r0,seconds=3.)
        if checked.verdict=="attained":
            cut=make_cut(p,cents,p.witness,top=2)
            actual=support.exhaustive(r0,.9)
            assert abs(cut.value(r0)-actual)<3e-6
            assert all(cut.value(r)<=d+1e-7 for r,d in zip(masks,answer))
            anchored += 1
    return valid,anchored


if __name__=="__main__":
    a,b=run()
    print(f'{a} comparisons with exact joint costs and {b} tight-at-witness checks passed.')
