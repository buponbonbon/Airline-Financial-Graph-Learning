"""Independent full state enumeration for the ledger projection. All periods proposed."""
import itertools as it
from evidence import *
def full(d,h,J):
 c,p,t,q,r=d;w=100*abs(c)/sum(abs(c))
 sign=np.sign(c)
 T=np.array(list(it.product(range(3),repeat=len(c))))
 # For each possible reference profile choose the largest absolute imbalances, allowing
 # either zero or one unprotected wrong case to survive.
 bal=sign[None,:,None]*w[None,:,None]*(np.eye(3)[p][None,:,:]-np.eye(3)[T])
 auto=bal[:,~r].sum(axis=1)
 best=abs(auto).sum(axis=1)
 for i in np.flatnonzero(r)[~h]:
  best=np.maximum(best,abs(auto+bal[:,i]).sum(axis=1))
 A=[np.ones(len(T))];b=[1.]
 for i in range(len(c)):
  for j in range(3):
   if not r[i] or J[r[:i].sum()] or j==p[i]:
    A.append((T[:,i]==j).astype(float));b.append(q[i,j])
 for a,s in set(zip(p[r],sign[r])):
  I=(p==a)&(sign==s)&r
  for j in range(3):
   A.append((T[:,I]==j)@w[I]);b.append(q[I,j]@w[I])
 result=linprog(-best,A_eq=np.array(A),b_eq=b,method='highs')
 assert result.success
 return -result.fun
if __name__=='__main__':
 rng=np.random.default_rng(9917);out=[]
 for i in range(24):
  c=rng.integers(1,50,6)*np.array([-1 if i%2 else 1,1,1,1,1,-1 if i%3 else 1])
  p=np.array([0,1,2,1,1,1]);t=np.tile(np.arange(3),(6,1))
  q=rng.dirichlet(np.ones(3),6)
  if i%2==0:q[3,0]=0;q[3]/=q[3].sum()
  r=np.arange(6)>=3;dat=(c,p,t,q,r)
  h=rng.integers(0,2,3).astype(bool);h[0]=False
  T=Test(dat,'upper',h)
  for j in range(8):
   J=(j>>np.arange(3)&1).astype(bool)
   lo,hi,_,_=T.lp(J)
   lp=full(dat,h,J)
   assert max(abs(lo-lp),abs(hi-lp))<1e-7,(i,j,lo,hi,lp)
   out.append([i,j,lo,hi,lp])
 a=pd.DataFrame(out,columns='instance retained_mask lower upper joint_law'.split())
 a.to_csv('general.csv',index=False)
 print(len(a),max(abs(a.upper-a.joint_law)))
