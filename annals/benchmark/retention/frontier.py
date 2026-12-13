"""Proposition 7. Compare the two-price algorithm with complete joint laws.
No municipal data are needed. Python 3, NumPy, pandas, SciPy.
"""
from itertools import product
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import linprog
def frontier(g,e,d,k,eps):
 # row h column l permits at most h checks and l retained rows
 m=len(g)
 ans=np.full((m+1,m+1),np.inf)
 for z in np.unique(np.r_[0,g]):
  for b in np.unique(np.r_[0,1,1-z/g[g>=max(z,1e-30)]]):
   t=np.full_like(ans,np.inf);t[0,0]=k*z
   for w,p,x in zip(g,e,d):
    prev=t.copy();t.fill(np.inf)
    for a,j in product(range(2),repeat=2):
     u=p*(eps if a else 1.)
     c=min(x,u)*max(0,w-z) if j else b*w*x+u*max(0,w*(1-b)-z)
     t[a:,j:]=np.minimum(t[a:,j:],prev[:m+1-a,:m+1-j]+c)
   ans=np.minimum(ans,t)
 return np.minimum.accumulate(np.minimum.accumulate(ans,axis=1),axis=0)
@lru_cache(None)
def states(m,k):
 # 0 correct, 1 safe corrected, 2 harmful corrected, 3 safe surviving, 4 harmful surviving
 T=np.array(list(product(range(5),repeat=m)))
 T=T[((T>=3).sum(1)<=k)]
 return T
def brute(g,e,d,k,eps,A):
 m=len(g);T=states(m,k)
 f=T>=3;p=T!=0;u=(T==2)|(T==4)
 s=(T==3)@g;v=(T==4)@g
 loss=(abs(A-s)+abs(s+v)+abs(-A-v))/2
 ans=np.full((m+1,m+1),np.inf)
 for bits in product(range(2),repeat=2*m):
  P=np.array(bits[:m],bool);D=np.array(bits[m:],bool)
  eq=np.vstack([np.ones(len(T)),p.T,u@g,u.T[D]])
  rhs=np.r_[1,e,g@d,d[D]]
  r=linprog(-loss,A_eq=eq,b_eq=rhs,A_ub=f.T,b_ub=e*np.where(P,eps,1.),method='highs')
  assert r.success
  a,j=P.sum(),D.sum()
  ans[a,j]=min(ans[a,j],-r.fun-A)
 return np.minimum.accumulate(np.minimum.accumulate(ans,axis=1),axis=0)
def main():
 rng=np.random.default_rng(70391);out=[]
 for j,(m,k,eps) in enumerate(product([3,4],[1,2,3],[0.,.05,.4,1.])):
  g=rng.integers(3,31,m)/50
  e=rng.integers(1,11,m)/10
  d=e*rng.integers(0,11,m)/10
  if j%4==0:d[0]=0.
  if j%4==2:d[-1]=e[-1]
  A=2.0
  assert sum(sorted(g)[-k:])<=A
  val=frontier(g,e,d,k,eps);ref=brute(g,e,d,k,eps,A)
  err=np.max(abs(val-ref))
  print(j,m,k,eps,err,flush=True)
  assert err<1e-8
  for h,l in product(range(m+1),repeat=2):
   out.append((j,m,k,eps,h,l,val[h,l],ref[h,l],abs(val[h,l]-ref[h,l])))
 pd.DataFrame(out,columns='instance m k epsilon checks retained dp full_law error'.split()).to_csv('frontier.csv',index=False)
 # Without the buffer, a nominally safe failure can reverse the imbalance.
 g=np.array([1.]);e=np.array([1.]);d=np.array([0.])
 assert frontier(g,e,d,1,0.)[0,0]==0
 assert abs(brute(g,e,d,1,0.,.25)[0,0]-.75)<1e-9
 print('PASS',len(out),'budget cells and buffer counterexample')
if __name__=='__main__':main()
