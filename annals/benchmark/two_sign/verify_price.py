from price import priced
from threshold import components,D,sweep
import numpy as np
from itertools import product
def main():
 rng=np.random.default_rng(124)
 for j in range(120):
  n=6
  c=rng.integers(1,80,n)*rng.choice((-1,1),n)
  p=rng.integers(0,4,n)
  t=np.tile(np.arange(4),(n,1))
  q=rng.dirichlet(np.ones(4),size=n)
  h,items=components(c,p,t,q)
  a=rng.integers(0,11).item()*(D//10)
  rho=rng.integers(0,D//4).item()
  k=j%4
  assert priced(items,k,a,0)==sweep(items,k,a)
  best=None
  for choice in product([0,1],repeat=n):
   caps=[k*(D-a),k*a]
   value=0
   for (w,g,x,X),r in zip(items,choice):
    b=a if g else D-a
    if r:
     f=min(x,b,caps[g])
     caps[g]-=f
     value+=w*(f+rho)
    else:value+=w*min(x,2*b-X)
   best=value if best is None else min(best,value)
  assert priced(items,k,a,rho)==200*best-120*rho*int(abs(c).sum())
 print('120 price sweeps match an exhaustive 7,680 roster comparisons in integer arithmetic.')
if __name__=='__main__':main()
