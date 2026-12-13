"""Check the proposed price-of-order comparison on generated one-group inputs.
Units omit the common factor two. No invoice data required.
"""
import numpy as np
from itertools import product
from scipy.optimize import linprog
def test(g,x,pi,k):
 b=np.minimum(x,pi)
 y=2*b-x
 C=k*pi
 n=len(x)
 def fractional(v):
  ids=np.argsort(-g)
  u=np.minimum(v[ids],np.maximum(0,C-np.r_[0.,np.cumsum(v[ids])[:-1]]))
  return g[ids]@u
 simple=g@np.minimum(y,0)+fractional(np.maximum(y,0))
 # Maximize over u first in the max-min order (before roster realization).
 matrix=np.zeros((n+1,2*n))
 matrix[0,:n]=1
 matrix[1:,:n]=-np.eye(n);matrix[1:,n:]=np.eye(n)
 lp=linprog(np.r_[np.zeros(n),-g],A_ub=matrix,b_ub=np.r_[C,np.zeros(n)],bounds=[(0,j) for j in b]+[(None,j) for j in y])
 # Min over r in [0,1] of the max, using the fractional knapsack LP dual.
 relaxed=linprog(np.r_[-g*y,C,b],A_ub=np.c_[np.diag(g),-np.ones(n),-np.eye(n)],b_ub=np.zeros(n),bounds=[(0,1)]*n+[(0,None)]*(n+1))
 assert lp.success and relaxed.success
 binary=min(sum(g*y*(1-r))+fractional(r*b) for r in map(np.array,product([0,1],repeat=n)))
 threshold=min(C*z+np.minimum(g*y,b*np.maximum(g-z,0)).sum() for z in np.r_[0,g])
 gaps=[abs(simple+lp.fun),abs(simple-relaxed.fun-g@y),abs(binary-threshold)]
 assert max(gaps)<1e-7 and binary>=simple-1e-7
 return simple,binary,max(gaps)
if __name__=='__main__':
 v=test(np.array([2.,1.]),np.array([.6,.4]),.4,1)
 print('Example',v)
 assert np.allclose(v[:2],[.6,.8])
 rng=np.random.default_rng(20261212);rows=[]
 for n in range(2,8):
  for _ in range(80):
   g=rng.integers(1,21,n).astype(float)
   x=rng.integers(0,101,n)/100
   pi=rng.integers(0,11)/10
   k=rng.integers(1,4)
   rows.append(test(g,x,pi,k))
 print('Passed',len(rows),'strict',sum(b>a+1e-7 for a,b,e in rows),'maximum numerical error',max(e for a,b,e in rows))
