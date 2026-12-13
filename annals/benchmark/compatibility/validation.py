"""Independent explicit joint-law programs and integral network flows on generated instances."""
import numpy as np
from itertools import product
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from core import Model,compress
from protect import top

def literal(c,p,t,q,r,h,k,eps,gamma=None):
 # All Cartesian destination vectors and all allowed failed-review subsets.
 n=len(p);b=t.shape[1]
 dest=np.array(list(product(range(b),repeat=n)))
 fail=np.array([z for z in product([0,1],repeat=n) if sum(z)<=k and not np.any(np.array(z)[~r])],bool)
 d=np.repeat(dest,len(fail),axis=0);f=np.tile(fail,(len(dest),1))
 wrong=d!=p
 v=np.eye(b)[p]-np.eye(b)[d]
 net=100./abs(c).sum()*(v*(c*(~r|f))[:,:,None]).sum(1)
 rows=np.eye(b)[d].reshape(len(d),-1).T
 marg=q.ravel()
 cost=np.abs(net).sum(1)/2
 if gamma is not None:
  S=(np.arange(2**b)[:,None]>>np.arange(b))&1
  cost=(net@S.T).ravel()
  rows=np.vstack([np.repeat(rows,len(S),axis=1),np.tile(np.eye(len(S)),len(d))])
  marg=np.r_[marg,gamma]
  f=np.repeat(f,len(S),0);wrong=np.repeat(wrong,len(S),0)
  # For the separate automatic payoff we can always correct all reviews.
 limits=(1-q[np.arange(n),p])[r]*np.where(h,eps,1.)
 lp=linprog(-cost,A_eq=csr_matrix(rows),b_eq=marg,A_ub=csr_matrix((wrong&f)[:,r].T,dtype=float),b_ub=limits)
 assert lp.success
 return -lp.fun

def ranks(c,p,t,q,r,h,k,eps,gamma):
 b=t.shape[1];S=(np.arange(len(gamma))[:,None]>>np.arange(b))&1
 w=100.*abs(c)/sum(abs(c));ids=np.flatnonzero(r)
 mark=np.zeros(len(c),bool);mark[ids]=h
 ids=ids[np.argsort(-w[ids],kind='stable')]
 den=10000
 # Integer scaling exact for the generated input grid.
 n=len(c);dest=1+n;pair=dest+n*b;sign=pair+n*len(S);sink=sign+len(S)
 M=np.zeros((sink+1,sink+1),dtype=np.int32)
 M[sign:sink,sink]=np.rint(k*gamma*den)
 F=[];B=[];raw=0
 for i in ids:
  q0=q[i,p[i]];u=(1-q0)*(eps if mark[i] else 1.)
  M[0,i+1]=round(u*den);raw+=u
  for z in range(len(S)):
   M[pair+i*len(S)+z,sign+z]=round(gamma[z]*den)
   for j in range(b):
    M[i+1,dest+i*b+j]=round(q[i,j]*den)
    if (S[z,p[i]]-S[z,j])*c[i]>0:M[dest+i*b+j,pair+i*len(S)+z]=den
  F.append(maximum_flow(csr_matrix(M),0,sink).flow_value/den)
  B.append(min(raw,k))
 delta=-np.diff(np.r_[w[ids],0])
 assert min(np.array(B)-np.array(F))>=-1e-8
 return delta@F,delta@(np.array(B)-np.array(F))
def check():
 rng=np.random.default_rng(13122026);rec=[];strict=0;distinct=0
 for j in range(96):
  n=4;b=3;c=rng.integers(1,61,n)*rng.choice([1,-1],n)
  q=rng.multinomial(20,[.4,.4,.2],n)/20
  p=rng.integers(0,2,n)
  t=np.tile(np.arange(b),(n,1))
  r=np.arange(n)<(2+j%2)
  h=rng.random(sum(r))<.45
  eps=[0.,.05,.25,1.][(j//2)%4];k=1+(j//8)%2
  gamma=rng.multinomial(20,[.125]*8)/20
  half=literal(c,p,t,q,r,h,k,eps,gamma)
  auto=literal(c,p,t,q,r,h,0,eps,gamma)
  flow,short=ranks(c,p,t,q,r,h,k,eps,gamma)
  e=1-q[np.arange(n),p]
  gross=top(100*abs(c[r])/sum(abs(c)),e[r]*np.where(h,eps,1.),k)
  rec.extend([abs(auto+flow-half),abs(gross-flow-short)])
  strict+=short>1e-7
  # Force the reviewed sources to contain more than one competing destination.
  dat=c,p,t,q,r
  exact=literal(*dat,h,1,eps)
  vals=[]
  for mode,extra in [('lower',0),('upper',9),('upper',0)]:
   M=Model(dat,mode,extra)
   # Drop the separate gross constraint for this risk calculation.
   fit,_=M.run(fixed=h,eps=eps,goal="net",ignore_gross=True)
   assert fit['status']==0
   vals.append(fit['net']/2)
  rec.extend([abs(vals[1]-exact),max(0.,vals[0]-exact,exact-vals[-1])])
  distinct+=vals[-1]-vals[0]>1e-7
 assert max(rec)<1e-6,max(rec)
 print('96 batches, 288 explicit joint-law LPs, 288 projected solves, 240 prefix flows. Max discrepancy or bracket violation',max(rec),'positive fixed-law gaps',strict,'positive calendar widths',distinct)
if __name__=='__main__':check()
