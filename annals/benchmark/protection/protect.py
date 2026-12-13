"""Minimum protected cardinality for the residual fractional knapsack."""
import numpy as np
def top(w,p,k):
 order=np.argsort(-w,kind='stable')
 return tail_sorted(w[order],p[order],k)
def tail_sorted(w,p,k):
 if not len(p):return 0.
 return float(w@np.minimum(p,np.maximum(0.,k-np.r_[0,p.cumsum()[:-1]])))
def frontier(w,p,post,k,hmax=None):
 # Return the minimum residual at each protection count, in descending amount order.
 n=len(w)
 if hmax is None:hmax=n
 m=min(hmax,n)
 ans=np.full(m+1,np.inf)
 for z in np.unique(np.r_[0.,w]):
  excess=np.maximum(w-z,0.)
  gains=np.sort(excess*(p-post))[::-1]
  ans=np.minimum(ans,k*z+p@excess-np.r_[0,gains[:m].cumsum()])
 return ans
def minimum(w,p,post,k,limit):
 n=len(w)
 if top(w,p,k)<=limit:return np.array([],dtype=int)
 if top(w,post,k)>limit:return None
 best=n+1
 chosen=None
 for z in np.unique(np.r_[0.,w[w<=limit/k]]):
  excess=np.maximum(w-z,0.)
  need=k*z+p@excess-limit
  if need<=0.:return np.array([],dtype=int)
  gains=excess*(p-post)
  ids=np.flatnonzero(gains>0.)
  if not len(ids):continue
  ix=ids[np.argsort(-gains[ids],kind='stable')]
  j=np.searchsorted(gains[ix].cumsum(),need-1e-12)+1
  if j<=len(ix) and j<best:
   chosen=ix[:j]
   best=j
 assert chosen is not None
 changed=p.copy()
 changed[chosen]=post[chosen]
 assert top(w,changed,k)<=limit+2e-10
 return chosen
def greedy(w,p,post,k,limit):
 # F(x) is the upper integral of largest weights through mass x.
 # Removing mass l at w before the k cutoff leaves F(k+l)-lw.
 order=np.argsort(-w,kind='stable')
 w,p,post=w[order],p[order].copy(),post[order]
 selected=[]
 n=len(w)
 while True:
  ends=p.cumsum()
  total=(w*p).cumsum()
  def integral(x):
   j=ends.searchsorted(x)
   i=np.minimum(j,n-1)
   return total[i]-w[i]*np.maximum(ends[i]-x,0.)
  initial=integral(k)
  if initial<=limit+1e-10:break
  ix=np.flatnonzero((p>post)&(ends-p<k))
  if not len(ix):return None
  delta=p[ix]-post[ix]
  gain=initial+delta*w[ix]-integral(k+delta)
  tie=ix[gain>=gain.max()-1e-12]
  i=tie[np.argmax(w[tie]*p[tie])]
  selected.append(order[i])
  p[i]=post[i]
 return np.array(selected,dtype=int)
def prefix(w,p,post,k,limit,score):
 order=np.argsort(-score,kind='stable')
 lo,hi=-1,len(order)
 if top(w,post,k)>limit:return None
 while hi-lo>1:
  mid=(hi+lo)//2
  v=p.copy()
  ix=order[:mid];v[ix]=post[ix]
  if top(w,v,k)<=limit:hi=mid
  else:lo=mid
 return order[:hi]
def compare(w,p,k,eps,limit):
 post=p*eps
 chosen=minimum(w,p,post,k,limit)
 if chosen is None:return {}
 result={'optimal':chosen,'amount':prefix(w,p,post,k,limit,w),'probability':prefix(w,p,post,k,limit,p),'money':prefix(w,p,post,k,limit,w*p),'greedy':greedy(w,p,post,k,limit)}
 for name,ids in result.items():
  assert ids is not None and len(ids)>=len(chosen)
  rem=p.copy()
  rem[ids]=post[ids]
  assert top(w,rem,k)<=limit+2e-9
 return result
