"""Find a feasible perfect-correction witness. Verify all amounts and quotas exactly."""
from examine import task_list,here
from paired import base
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from hashlib import sha256
import numpy as np,pandas as pd
D=10**10
def check(c,p,t,q,r):
 n=len(c)
 assert n-round(.8*n)<=r.sum()<=n-round(.2*n)
 assert 5*abs(c)[~r].sum()>=2*abs(c).sum()
 assert all(abs(n*r[g].sum()-len(g)*r.sum())<=n for g in np.array_split(np.argsort(abs(c),kind='stable'),10))
 error=0
 for i in np.flatnonzero(~r):
  frac=[float(x).as_integer_ratio() for x in q[i]]
  unit=max(d for _,d in frac)
  counts=[u*(unit//d) for u,d in frac]
  wrong=sum(x for j,x in zip(t[i],counts,strict=True) if j!=p[i])
  error+=abs(int(c[i]))*((D*wrong+sum(counts)-1)//sum(counts))
 return 200*error,D*int(abs(c).sum())
def run():
 rows=[]
 for key,(c,p,t,q) in task_list():
  arm,s,m,k=key
  if k!=1 or arm=='october':continue
  w=100.*abs(c)/abs(c).sum()
  n=len(c)
  gross=w*(q*(p[:,None]!=t)).sum(axis=1)
  A,b=base(w)
  f=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0.,1.),constraints=LinearConstraint(csr_matrix(np.vstack([A,-gross])),-np.inf,np.r_[b,2.49999-gross.sum()]),options={'time_limit':3.})
  r=f.x>.5 if f.x is not None else None
  num,den=(None,None) if r is None else check(c,p,t,q,r)
  if r is not None:assert num<5*den
  rows.append(dict(arm=arm,site=s,month=m,n=n,work=None if r is None else int(r.sum()),net_numerator=str(num),denominator=str(den),net_upper=None if r is None else num/den,
   value=None if r is None else w[~r].sum(),roster=None if r is None else sha256(r.tobytes()).hexdigest(),status=f.status,
   inputs=sha256(b''.join(a.tobytes() for a in (c,p,t,q))).hexdigest()))
  pd.DataFrame(rows).to_csv(here/'pass-zero.csv',index=False)
 df=pd.DataFrame(rows)
 cert=pd.read_csv(here/'threshold.csv').query('mode=="grid" and cap==1 and arm!="october"')
 out=df.merge(cert[['arm','site','month','inputs','excluded','bound']],on=['arm','site','month','inputs'],validate='1:1')
 assert len(out)==74
 out['pass_zero']=out.net_upper<=5
 out['switch']=out.pass_zero&out.excluded
 out.to_csv(here/'switch-exact.csv',index=False)
 print(out.groupby('arm')[['pass_zero','excluded','switch']].sum())
 print(out[['pass_zero','excluded','switch']].sum())
 print(out[out.switch].groupby('site').size())
 print(out[~out.pass_zero][['arm','site','month','status']])
if __name__=='__main__':run()
