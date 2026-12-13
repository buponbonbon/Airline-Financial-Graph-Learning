"""Enumerate rosters, assignments and failures on small signed instances."""
from check_finite_sign import enumeration
from certificate import search,certificate,D
from modal import components,test
from itertools import product
import numpy as np
def main():
 rng=np.random.default_rng(20261212)
 ntests=0
 for j in range(48):
  c=rng.choice((-1,1),4)*rng.integers(1,1000,4)
  p=rng.integers(0,3,4)
  t=np.tile(np.arange(3),(4,1))
  q=rng.dirichlet(np.ones(3),size=4)
  new=rng.dirichlet(np.ones(3),size=4)
  k=j%4
  vals=search(c,p,t,q,k)
  floor,free=1e9,1e9
  for a in product((0,1),repeat=4):
   r=np.array(a,dtype=bool)
   net=enumeration(c,p,t,q,r,k)
   perturbed=enumeration(c,p,t,new,r,k)
   lip=100*(abs(c)@abs(q-new).sum(axis=1))/abs(c).sum()
   assert abs(net-perturbed)<=lip+1e-7
   free=min(free,net)
   if 5*abs(c)[~r].sum()>=2*abs(c).sum():floor=min(floor,net)
   ntests+=1
  h,items=components(c,p,t,q)
  assert max(test(items,k,a) for a in range(0,D+1,D//10))/(D*abs(c).sum().item())<=free+1e-7
  for mode,(val,s,pr,price) in vals.items():
   numer,den=certificate(c,p,t,q,k,s,round(pr*D),round(price*D))
   assert -1e-9<=val-numer/den<1e-6
   assert val<=(free if mode=='free' else floor)+1e-7
 print('48 independent four-case instances. Modal grid and all three extended screens passed. Verified',ntests,'rosters and paired perturbation bounds using',ntests*2,'joint-law LPs.')
if __name__=='__main__':main()
