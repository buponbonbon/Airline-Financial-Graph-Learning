"""Independent LP with all destination vectors, failure subsets and both signs."""
import numpy as np
from itertools import product,combinations
from scipy.optimize import linprog
from threshold import sweep,D,components
from modal import test
def check():
 rng=np.random.default_rng(92382)
 count=0
 for j in range(48):
  c=rng.choice((-1,1),4)*rng.integers(1,100,size=4)
  p=rng.integers(0,3,4)
  t=np.tile(np.arange(3),(4,1))
  q=rng.dirichlet(np.ones(3),size=4)
  k=j%4
  h,items=components(c,p,t,q)
  a=(j%11)*(D//10)
  weights=c*100/abs(c).sum()
  sign=np.where(np.arange(3)==h,1.,-1.)
  states=np.asarray(list(product(range(3),repeat=4)))
  pays=(sign[p]-sign[states])*weights
  proj=np.vstack((pays,-pays))
  A=np.stack([(states==s).T for s in range(3)],axis=1).reshape(12,-1)
  eq=np.vstack((np.tile(A,(1,2)),np.repeat([1.,0.],len(states))))
  rhs=np.r_[q.ravel(),a/D]
  optimal=1e10
  for r in product([False,True],repeat=4):
   coeff=np.array(r)
   mask=np.flatnonzero(coeff)
   pay=proj[:,~coeff].sum(axis=1)
   extra=np.zeros(len(proj))
   for length in range(1,k+1):
    for fail in combinations(mask,length):
     extra=np.maximum(extra,proj[:,fail].sum(axis=1))
   fit=linprog(-pay-extra,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
   assert fit.success
   optimal=min(optimal,-fit.fun)
   count+=1
  val=sweep(items,k,a)/(D*int(abs(c).sum()))
  assert -1e-7<=optimal-val<=1e-6,(j,optimal,val)
  for b in range(0,D+1,D//10):assert sweep(items,k,b)>=test(items,k,b)
 print('Sweep verified against the minimum over all 16 rosters in each of 48 instances using',count,'explicit two-sign LPs.')
if __name__=='__main__':check()
