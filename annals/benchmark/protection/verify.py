"""Verify against explicit joint laws and brute force. No archive inputs."""
from itertools import product
from bounds import curve,two
from protect import minimum,greedy,prefix,top,frontier
from tolerance import tolerance
from scipy.optimize import linprog
import numpy as np
def check():
 rng=np.random.default_rng(240519)
 num=0
 for j in range(48):
  n=4
  r=np.arange(n)<(2+j%3)
  k=1+(j//3)%2
  eps=[0.,.01,.05,.3,1.][j%5]
  prop=rng.integers(3,size=n)
  q=rng.dirichlet([1,1,1],size=n)
  e=1-q[np.arange(n),prop]
  c=rng.integers(1,20,size=n)*rng.choice([-1,1],size=n)
  w=abs(c).astype(float)
  m=int(r.sum())
  dest=np.array(list(product(range(3),repeat=n)))
  fail=np.array([v for v in product([False,True],repeat=n) if sum(v)<=k and not np.any(v&~r)])
  fs=np.tile(fail,(len(dest),1))
  ds=np.repeat(dest,len(fail),axis=0)
  survive=(ds!=prop)&fs
  g=survive@w
  delta=((np.eye(3)[prop]-np.eye(3)[ds])*c[None,:,None]*((~r)|fs)[:,:,None]).sum(axis=1)
  net=np.abs(delta).sum(1)
  A=np.eye(3)[ds].reshape(len(ds),-1).T
  h0=np.bincount(prop).argmax()
  x=(q*((np.arange(3)==h0)!=(prop[:,None]==h0))).sum(1)
  f=(prop==h0)==(c>0)
  a=[.0,.3,.5,.9,1.][(j//2)%5]
  signs=np.where(np.arange(3)==h0,1.,-1.)
  signed=delta@signs
  eq=np.vstack([np.hstack([A,A]),np.repeat([1.,0.],len(g))])
  grossmin=np.full(m+1,np.inf);netmin=grossmin.copy()
  D=rng.uniform(.05,.95)*top(w[r],e[r],k)
  options=[]
  for v in product([False,True],repeat=m):
   sel=np.r_[np.array(v),np.zeros(n-m,dtype=bool)]
   h=int(sel.sum())
   U=survive[:,sel].T.astype(float)
   b=eps*e[sel]
   def solve(cost,extra=False):
    lp=linprog(-cost,A_ub=np.hstack([U,U]) if extra else U,b_ub=b,A_eq=eq if extra else A,b_eq=np.r_[q.ravel(),a] if extra else q.ravel(),bounds=(0,None))
    assert lp.success
    return -lp.fun
   G=solve(g)
   N=solve(net)
   S=solve(np.r_[signed,-signed],True)
   num+=3
   mass=e*np.where(sel,eps,1.)
   assert abs(G-top(w[r],mass[r],k))<1e-7
   grossmin[h]=min(grossmin[h],G);netmin[h]=min(netmin[h],N)
   assert N<=2*(w[~r]@e[~r]+G)+1e-7
   fav=np.minimum(x,np.where(f,a,1-a))
   val=w[~r]@(2*fav-x)[~r]
   for mark,pi in [(True,a),(False,1-a)]:
    z=r&(f==mark)
    val+=top(w[z],np.minimum(fav,mass)[z],k*pi)
   assert abs(2*val-S)<1e-7 and S<=N+1e-7
   options.append((h,sel))
  assert np.allclose(grossmin,frontier(w[r],e[r],eps*e[r],k))
  assert np.allclose(grossmin,curve(w[r],e[r],eps*e[r],k,m))
  best=minimum(w[r],e[r],eps*e[r],k,D)
  assert (len(best) if best is not None else m+1)==np.flatnonzero(np.r_[grossmin<=D,True])[0]
  cap=rng.uniform(0,2*w.sum())
  assert two(w,e,x,f,r,eps,k,cap,m)<=np.flatnonzero(np.r_[netmin<=cap,True])[0]
  for h in range(m+1):
   t=tolerance(w[r],e[r],k,D,h)
   def possible(val):
    return min(top(w[r],(e*np.where(sel,val,1.))[r],k) for l,sel in options if l==h)<=D+1e-9
   if t<0:assert not possible(0.)
   else:
    assert possible(t)
    if t<.99999:assert not possible(t+1e-5)
  if best is not None:
   gg=greedy(w[r],e[r],eps*e[r],k,D)
   rem=e[r].copy()
   for i in gg:
    assert top(w[r],rem,k)>D-1e-7
    trials=[top(w[r],np.where(np.arange(m)==l,eps*e[r],rem),k) for l in range(m)]
    assert trials[i]<min(trials)+1e-7
    rem[i]=e[i]*eps
   assert top(w[r],rem,k)<=D+1e-7
   for score in [w[r],e[r],w[r]*e[r]]:
    ids=prefix(w[r],e[r],eps*e[r],k,D,score)
    assert len(ids)>=len(best)
    for t in range(len(ids)+1):
     rem=e[r].copy();rem[ids[:t]]*=eps
     assert (top(w[r],rem,k)<=D)==(t==len(ids))
 assert np.allclose(frontier(np.array([2.,3.,4.]),np.array([1.,.6,.4]),np.zeros(3),1),[3.4,2.6,1.6,0.])
 print('PASS: 48 generated batches,',num,'joint-law LPs, including signed, gross and fixed-sign objectives.')
if __name__=='__main__':check()
