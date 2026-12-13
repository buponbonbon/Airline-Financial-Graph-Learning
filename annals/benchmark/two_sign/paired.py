"""Two opposite calendar signs give a family of roster-independent lower certificates."""
import numpy as np,pandas as pd
from examine import samples,here
from scipy.optimize import linprog
from time import monotonic
from itertools import product

def base(w):
 n=len(w)
 rows=[np.ones(n),-np.ones(n),w]
 rhs=[n-round(.2*n),round(.8*n)-n,60.]
 for group in np.array_split(np.argsort(w,kind='stable'),10):
  h=np.full(n,-len(group)/n)
  h[group]+=1.
  rows.extend((h,-h))
  rhs.extend((1.,1.))
 return np.array(rows),np.array(rhs)
def coefficients(c,p,t,q,k):
 # Draw a partition of proposal periods. All target-only periods use sign -1.
 w=100*np.abs(c)/np.abs(c).sum()
 periods,ix=np.unique(p,return_inverse=True)
 for signs in product([1,-1],repeat=len(periods)):
  s=np.array(signs)
  a=s[ix]
  dest=np.full(t.shape,-1)
  for j,b in enumerate(periods):dest[t==b]=s[j]
  cross=(q*(a[:,None]!=dest)).sum(1)
  first=(np.sign(c)*a)>0
  for prob in [.5,.6,.4,.7,.3,.8,.2,.9,.1,1.,0.]:
   alpha=np.where(first,prob,1.-prob)
   avail=np.minimum(cross,alpha)
   automatic=2*w*(2*avail-cross)
   yield signs,prob,automatic,avail,first

def compute(c,p,t,q,k):
 start=monotonic()
 w=100*np.abs(c)/np.abs(c).sum()
 # Compute a universal violation bound by minimizing the worst lower certificate.
 h,b=base(w)
 m=len(w)
 rows=np.c_[h,np.zeros(len(h))]
 cost=np.r_[np.zeros(m),1.]
 best=0.
 settings=list(coefficients(c,p,t,q,k))
 for step in range(100):
  fit=linprog(cost,A_ub=rows,b_ub=b,bounds=[(0,1)]*m+[(0,None)],method='highs')
  if not fit.success:raise RuntimeError(fit.message)
  best=fit.fun
  x=fit.x[:-1]
  if best>5+1e-5:break
  order=np.argsort(-w*x,kind='stable')
  violated=[]
  for signs,prob,a,avail,first in settings:
   u=np.zeros(m)
   for pos,cap in ((True,k*prob),(False,k*(1-prob))):
    ids=order[first[order]==pos]
    if len(ids):
     mass=avail[ids]
     u[ids]=np.minimum(mass,np.maximum(0.,cap-np.r_[0.,mass.cumsum()[:-1]]))
   coef=2*w*u-a
   violation=a.sum()+coef@x-best
   if violation>1e-7: violated.append((violation,coef,a.sum()))
  if not violated:break
  chosen=sorted(violated,key=lambda e:-e[0])[:8]
  rows=np.vstack([rows,*[np.r_[a,-1.] for _,a,_ in chosen]])
  b=np.r_[b,[-z for _,_,z in chosen]]
  if step>10 and best<4.95:break
 return best,step,monotonic()-start
if __name__=='__main__':
 out=[]
 for site,m,k,l,args in samples():
  val,it,sec=compute(*args,k)
  out.append(dict(site=site,month=m,cap=k,bound=val,iteration=it,seconds=sec))
  print(out[-1],flush=True)
  pd.DataFrame(out).to_csv(here/'paired.csv',index=False)
