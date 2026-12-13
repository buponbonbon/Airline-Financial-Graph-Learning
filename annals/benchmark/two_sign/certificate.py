"""Search and independently certify roster-free lower bounds, with ablations."""
from examine import task_list,here,bench
from paired import coefficients
import numpy as np,pandas as pd
from hashlib import sha256
from time import monotonic
D=10**10
def search(c,p,t,q,k):
 w=100*abs(c)/abs(c).sum()
 order=np.argsort(-w,kind='stable')
 best={}
 for s,b,a,avail,first in coefficients(c,p,t,q,k):
  u=np.zeros(len(c))
  for pos,cap in [(True,k*b),(False,k*(1-b))]:
   ids=order[first[order]==pos]
   if len(ids):
    v=avail[ids]
    u[ids]=np.minimum(v,np.maximum(0.,cap-np.r_[0.,v.cumsum()[:-1]]))
  f=2*w*u
  slope=(a-f)/w
  idx=np.argsort(-slope,kind='stable')
  price=max(0.,slope[idx[np.searchsorted(w[idx].cumsum(),60.)]])
  bound=np.minimum(a,f+price*w).sum()-60.*price
  for key,val,rho in [('combined',bound,price),('free',np.minimum(a,f).sum(),0.),('single',bound if b in [0.,1.] else -1e9,price)]:
   if key not in best or val>best[key][0]:best[key]=val,s,b,rho
 return best
def certificate(c,p,t,q,k,signs,prob,price):
 # Exact integer arithmetic for the stored binary64 forecast normalized by row.
 mapping=dict(zip(sorted(set(map(int,p))),signs,strict=True))
 budget={1:k*prob,-1:k*(D-prob)}
 total=sum(abs(int(x)) for x in c)
 value=-60*price*total
 for i in sorted(range(len(c)),key=lambda i:-abs(int(c[i]))):
  src=mapping[int(p[i])]
  direction=src if c[i]>0 else -src
  mass=prob if direction==1 else D-prob
  ratios=[float(x).as_integer_ratio() for x in q[i]]
  scale=max(z[1] for z in ratios)
  raw=[a*(scale//b) for a,b in ratios]
  cross=sum(a for a,j in zip(raw,t[i]) if mapping.get(int(j),-1)!=src)
  x,rem=divmod(D*cross,sum(raw))
  assert 0<=x<=D
  f=min(x,mass,budget[direction])
  budget[direction]-=f
  # Floor both branches of min(x,2 alpha-x) separately.
  auto=min(x,2*mass-x-int(rem!=0))
  value+=100*abs(int(c[i]))*min(2*auto,2*f+price)
 assert min(budget.values())>=0
 return value,total*D
def run():
 old=pd.concat([pd.read_csv(bench/s).assign(arm='original') for s in
  ['capped_pricing/results/forecast-eval-5.csv','capped_pricing/results/forecast-eval-transfer.csv','rusko/results/capped-forecast.csv']]+[pd.read_csv(bench/'forecast_transfer/results/capped-forecast.csv')])
 old=old.query('method=="capped_path"').set_index(['arm','site','month','cap'])
 assert len(old)==148 and old.index.is_unique
 out=[]
 for key,args in task_list():
  arm,site,m,k=key
  if arm!='october':assert int(old.loc[key,'n'])==len(args[0])
  stamp=sha256(b''.join(a.tobytes() for a in args)).hexdigest()
  start=monotonic()
  opt=search(*args,k)
  elapsed=monotonic()-start
  for mode,(bound,signs,pr,price) in opt.items():
   rho=round(price*D)
   a=round(pr*D)
   num,den=certificate(*args,k,signs,a,rho)
   assert -1e-10 < bound-num/den <1e-6
   out.append(dict(arm=arm,site=site,month=m,cap=k,n=len(args[0]),mode=mode,
    partition=''.join('+' if s>0 else '-' for s in signs),prob_scaled=a,price_scaled=rho,
    numerator=str(num),denominator=str(den),bound=num/den,excluded=num>5*den,
    min_tv_points=max(0,(num-5*den)/(2*den)),search_seconds=elapsed,inputs=stamp))
 df=pd.DataFrame(out)
 df.to_csv(here/'certificate.csv',index=False)
 d=df.query('arm!="october"')
 print(d.groupby('mode').excluded.sum(),flush=True)
 print(d.query('mode=="combined" and excluded').describe().to_string())
 print(d.query('mode=="combined" and excluded').groupby('arm').bound.agg(['min','mean','median','max']))
if __name__=='__main__':run()
