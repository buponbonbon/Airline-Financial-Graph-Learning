"""Sparse edge-marginal risk upper bounds with optional cycle inequalities."""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def pair_edges(edges):
    data=sorted({tuple(sorted(edge)) for edge in edges})
    return data,{edge:i for i,edge in enumerate(data)}


def triangles(buckets,lookup):
    neighbors={b:set() for b in range(buckets)}
    for u,v in lookup:
        neighbors[u].add(v)
        neighbors[v].add(u)
    for a,adj in neighbors.items():
        for b,c in combinations(sorted(x for x in adj if x>a),2):
            if (b,c) in lookup:
                yield [lookup[(a,b)],lookup[(a,c)],lookup[(b,c)]]


def rows_to_matrix(rows,n):
    row,col,val=[],[],[]
    for i,entries in enumerate(rows):
        for j,x in entries:
            row.append(i)
            col.append(j)
            val.append(x)
    return coo_matrix((val,(row,col)),shape=(len(rows),n)).tocsr()


def upper(bits,edges,fixed,reviewed,keep,triangle=False):
    """Local relaxation; consistent edge laws are exact when the graph is a forest."""
    if not len(edges):
        return 0.
    undirected,locations=pair_edges(edges)
    count=len(undirected)
    m=len(edges)
    n=bits+4*count+2*m
    eq,beq=[],[]
    inequality,limit=[],[]
    objective=np.zeros(n)
    bounds=[(0.,1.)]*(bits+4*count)+[(0.,keep)]*m+[(0.,1.)]*m
    edge_col=lambda j,state: bits+4*j+state
    for j,(u,v) in enumerate(undirected):
        eq.append([(edge_col(j,k),1.) for k in range(4)])
        eq.append([(edge_col(j,k),1.) for k in (2,3)]+[(u,-1.)])
        eq.append([(edge_col(j,k),1.) for k in (1,3)]+[(v,-1.)])
        beq.extend([1.,0.,0.])
    for k,(u,v) in enumerate(edges):
        j=locations[tuple(sorted((u,v)))]
        active,against=(2,1) if u<v else (1,2)
        positive=edge_col(j,active)
        negative=edge_col(j,against)
        y,z=bits+4*count+k,bits+4*count+m+k
        inequality.extend([[(y,1.),(positive,-1.)],[(negative,1.),(z,-1.)]])
        limit.extend([0.,1.-keep])
        objective[positive]-=fixed[k]
        objective[negative]+=fixed[k]
        objective[y]-=reviewed[k]
        objective[z]+=reviewed[k]
    if triangle:
        for ids in triangles(bits,locations):
            for subset in ([ids[0]],[ids[1]],[ids[2]],ids):
                inequality.append([(edge_col(j,s),1. if j in subset else -1.)
                                   for j in ids for s in (1,2)])
                limit.append(len(subset)-1)
    result=linprog(objective,A_ub=rows_to_matrix(inequality,n),b_ub=limit,
                   A_eq=rows_to_matrix(eq,n),b_eq=beq,bounds=bounds,method='highs')
    if not result.success:
        raise ArithmeticError(result.message)
    return float(-result.fun)


def verify():
    from edge_oracle import Component
    rng=np.random.default_rng(96143)
    checked=0
    for bits in range(3,10):
        for _ in range(10):
            arc=np.array([(u,rng.integers(u)) for u in range(1,bits)])
            if checked%2:
                arc=np.r_[arc,arc[:2,::-1]]
            fixed=rng.uniform(0,100,len(arc))
            reviewed=rng.uniform(0,100,len(arc))
            keep=float(rng.uniform())
            a,b=Component(arc,bits).law(fixed,reviewed,keep,5)
            exact=fixed@a+reviewed@b
            assert abs(upper(bits,arc,fixed,reviewed,keep)-exact)<1e-7
            checked+=1
    arc=np.array([[0,1],[1,2],[2,0]])
    fixed,reviewed=np.zeros(3),np.ones(3)
    plain=upper(3,arc,fixed,reviewed,.5)
    cycle=upper(3,arc,fixed,reviewed,.5,triangle=True)
    a,b=Component(arc,3).law(fixed,reviewed,.5,5)
    assert plain>cycle+1e-6 and abs(cycle-(fixed@a+reviewed@b))<1e-8
    print(f'{checked} exact forest checks, with a strict triangle-cut example: {plain} to {cycle}.')


if __name__=='__main__':
    verify()
