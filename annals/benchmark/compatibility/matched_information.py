"""Three-period information-loss family. Monetary units are percentage points."""
import numpy as np
import pandas as pd
from core import Model
from math import ceil
from fractions import Fraction as F
def generate(n,kind,e):
 m=20*n
 # A=0, C=1, B=2. Interleave reviewed and automatic rows.
 c=np.ones(2*m,dtype=int)
 p=np.arange(2*m)%2==0
 r=p.copy()
 p=p.astype(int)
 q=np.zeros((2*m,3));q[:,0]=1.
 q[1:2*n-1:2]=[0.,0.,1.]
 q[2*n-1]=[float(2*e/3),0.,float(1-2*e/3)]
 if kind=='uniform':
  d=[e/m]*m
 else:
  d=[4*e/5]+[e/(5*(m-1))]*(m-1)
 assert sum(d)==e and all(0<x<e for x in d)
 q[r,2]=list(map(float,d));q[r,1]=float(1-e);q[r,0]=float(e)-q[r,2]
 if e<F(1,2):assert np.all(np.argmax(q[r],axis=1)==p[r])
 t=np.tile(np.arange(3),(len(c),1))
 return (c,p,t,q,r),d
def summaries(data):
 c,p,t,q,r=data
 return [c,p,r,q[np.arange(len(c)),p],q[~r],np.eye(3)[p].T@(q*c[:,None]),(np.abs(t-p[:,None])*q).sum(axis=1)]
def test():
 rows=[]
 from itertools import product
 for n,e in product([2,3,4,5,8,10,20,25,50],[F(1,20),F(1,10),F(2,5),F(3,4)]):
  m=20*n
  pair=[generate(n,kind,e) for kind in ['concentrated','uniform']]
  for x,y in zip(*[summaries(data) for data,d in pair]):np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)
  for kind,(data,d) in zip(['concentrated','uniform'],pair):
   M=Model(data,'lower')
   assert M.S.shape==(8,3)
   for eps in [F(0),F(1,100),F(1,20)]:
    resid=sum(d)
    expected=-1
    for j,x in enumerate(d,1):
     resid-=max(F(0),x-e*eps)
     if resid<=2*e/3:expected=j;break
    if not eps:assert expected==(1 if kind=='concentrated' else ceil(m/3))
    if eps==F(1,20):assert expected==(1 if kind=='concentrated' else -1)
    info,h=M.run(eps=float(eps),guard=0.,seconds=25.)
    assert info['status'] in (0,2),info
    got=info.get('count',-1)
    assert expected==got,(n,kind,eps,expected,info)
    if got!=-1:assert info['net']<=5+1e-7 and info['gross']<=8+1e-7
    err=0.
    # Test both sides of the decision boundary and the two extreme budgets.
    for size in set([0,1,m,max(0,expected-1),max(0,expected)]):
     h=np.arange(m)<size
     fail=sum(min(v,eps*e) if h[i] else v for i,v in enumerate(d))
     theory=5+float((2*fail-4*e/3)*F(5,2*n))
     val,_=M.run(fixed=h,eps=float(eps),goal='net',ignore_gross=True)
     assert val['status']==0
     err=max(err,abs(theory-val['net']))
    assert err<1e-7
    rows.append(dict(n=n,m=m,error_probability=float(e),profile=kind,eps=float(eps),formula=expected,solver=got,max_error=err))
    print(m,e,kind,eps,got,err,flush=True)
 df=pd.DataFrame(rows);df.to_csv('matched_information.csv',index=False)
 print('PASS',len(rows),'integer solves, max error',max(df.max_error))
if __name__=='__main__':test()
