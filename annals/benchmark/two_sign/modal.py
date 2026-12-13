"""Proof-carrying modal-period tests. All evaluations use Python integers."""
from examine import task_list,here
from certificate import D
from collections import Counter
import pandas as pd
from time import monotonic
from hashlib import sha256

def components(c,p,t,q):
 modal=min(Counter(map(int,p)).items(),key=lambda pair:(-pair[1],pair[0]))[0]
 items=[]
 for ci,pi,ti,qi in zip(c,p,t,q,strict=True):
  inside=int(pi)==modal
  first=inside==(int(ci)>0)
  pairs=[float(v).as_integer_ratio() for v in qi]
  unit=max(b for _,b in pairs)
  probs=[a*(unit//b) for a,b in pairs]
  x=sum(v for v,d in zip(probs,ti,strict=True) if (int(d)==modal)!=inside)
  low,rem=divmod(D*x,sum(probs))
  items.append((abs(int(ci)),first,low,low+int(rem!=0)))
 return modal,sorted(items,key=lambda item:-item[0])
def test(items,k,a):
 assert 0<=a<=D
 rem=[k*(D-a),k*a]
 total=0
 for amount,first,lo,hi in items:
  alpha=a if first else D-a
  y=min(lo,2*alpha-hi)
  u=min(max(y,0),rem[first])
  rem[first]-=u
  total+=amount*(min(y,0)+u)
 assert min(rem)>=0
 return 200*total
def run():
 data=[]
 for key,args in task_list():
  arm,s,m,k=key
  start=monotonic()
  h,items=components(*args)
  den=D*sum(row[0] for row in items)
  grid=[(test(items,k,a),a) for a in range(0,D+1,D//10)]
  duration=monotonic()-start
  for mode,(num,alpha) in [('single',max(grid[0],grid[-1])),('half',grid[5]),('grid',max(grid))]:
   data.append(dict(arm=arm,site=s,month=m,cap=k,n=len(items),mode=mode,period=h,alpha_scaled=alpha,
    numerator=str(num),denominator=str(den),bound=num/den,excluded=num>5*den,
    min_tv_points=max(0,(num-5*den)/(2*den)),seconds=duration,
    inputs=sha256(b''.join(a.tobytes() for a in args)).hexdigest()))
 df=pd.DataFrame(data)
 df.to_csv(here/'modal.csv',index=False)
 d=df.query('arm!="october"')
 print(d.groupby(['arm','mode']).excluded.sum().to_string())
 print(d.groupby('mode').excluded.sum())
 print(d.query('mode=="grid" and excluded').groupby('arm').bound.agg(['min','mean','median','max']))
 print(d.query('mode=="grid" and excluded').describe().to_string())
 print(d.query('mode=="grid" and site=="inkoo" and arm=="ordered"')[['month','cap','bound']])
if __name__=='__main__':run()
