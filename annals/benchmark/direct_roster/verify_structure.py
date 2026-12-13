"""Check the max-cut specialization, cycle examples and chronological oracle."""

from itertools import combinations,product

import numpy as np

from joint_exact import Instance,Support


def graph_instance(edges, weights, both):
    pairs = edges + [(v,u) for u,v in edges] if both else edges
    amount = weights+weights if both else weights
    return Instance(np.asarray(amount),np.fromiter((u for u,v in pairs),int),
                    tuple(np.array([v]) for u,v in pairs),
                    tuple(np.array([.5]) for _ in pairs))


def verify_maxcut():
    rng = np.random.default_rng(172360)
    complete = list(combinations(range(4),2))
    for sample in range(14):
        included = rng.choice(len(complete),rng.integers(2,7),replace=False)
        e = [complete[i] for i in included]
        w = rng.integers(1,10,len(e)).tolist()
        cut = max(sum(a for (u,v),a in zip(e,w) if signs[u] != signs[v])
                  for signs in product((0,1),repeat=4))
        support = Support(graph_instance(e,w,True))
        worst = support.exhaustive(np.zeros(support.n,dtype=int),0.)
        assert abs(worst-100*cut/sum(w)) < 1e-7
    return 14


def verify_path():
    rng = np.random.default_rng(884330)
    for B in range(4,14):
        edges=[(i,(i+1)%B) for i in range(B)]
        e=edges+[(x,(x+int(y))%B) for x,y in zip(range(B),rng.integers(1,4,B))]
        instance=graph_instance(e,[1]*len(e),False)
        slow,fast=Support(instance,"explicit"),Support(instance,"path")
        for _ in range(9):
            mu=rng.normal(0,7,fast.states)
            assert abs(fast.separate(mu)[2]-slow.separate(mu)[2])<1e-7
    B=180
    long=Support(graph_instance([(i,i+1) for i in range(B-1)], [1]*(B-1), False))
    assert long.width==1
    _,cost,violation=long.separate(np.zeros(long.states))
    assert abs(cost-violation)<1e-7 and cost>99
    return 90


def verify_cycles():
    for B in (3,4,5,6,7,8,9):
        s=Support(graph_instance([(i,(i+1)%B) for i in range(B)],[1]*B,False))
        found=s.exhaustive(np.zeros(s.n,dtype=int),0.)
        expected=(B-B%2)*100/B
        assert abs(found-expected)<1e-7


if __name__=="__main__":
    n=verify_maxcut()
    m=verify_path()
    verify_cycles()
    print(f"{n} weighted Max-Cut encodings, 7 cycles and {m} explicit-vs-path oracle comparisons passed.")
