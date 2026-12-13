"""Exact threshold sweep for the minimum over rosters at a fixed two-sign law."""
from examine import task_list,here,bench
from modal import components,D
from hashlib import sha256
from time import monotonic
import pandas as pd

def sweep(items,k,a):
 total=0
 for group,prob in [(True,a),(False,D-a)]:
  # Amounts are integer cents. Events track affine pieces at integer thresholds.
  intercept=0
  slope=k*prob
  events={}
  def update(t,dc,ds):
   c,s=events.get(t,(0,0))
   events[t]=c+dc,s+ds
  for w,g,lo,hi in items:
   if g!=group:continue
   b=min(lo,prob)
   y=min(lo,2*prob-hi)
   intercept+=w*y
   if y>0:
    assert b>=y
    start=w*(b-y)//b+1
    update(start,w*(b-y),-b)
    update(w,-w*b,b)
  best=intercept
  for threshold,(dc,ds) in sorted(events.items()):
   intercept+=dc
   slope+=ds
   best=min(best,intercept+threshold*slope)
  total+=best
 return 200*total
def run():
 data=[]
 for key,args in task_list():
  arm,s,m,k=key
  start=monotonic()
  h,items=components(*args)
  den=D*sum(row[0] for row in items)
  grid=[(sweep(items,k,a),a) for a in range(0,D+1,D//10)]
  duration=monotonic()-start
  for mode,(num,alpha) in [('single',max(grid[0],grid[-1])),('half',grid[5]),('grid',max(grid))]:
   data.append(dict(arm=arm,site=s,month=m,cap=k,n=len(items),mode=mode,period=h,alpha_scaled=alpha,
    numerator=str(num),denominator=str(den),bound=num/den,excluded=num>5*den,
    min_tv_points=max(0,(num-5*den)/(2*den)),seconds=duration,
    inputs=sha256(b''.join(a.tobytes() for a in args)).hexdigest()))
 df=pd.DataFrame(data)
 df.to_csv(here/'threshold.csv',index=False)
 d=df.query('arm!="october"')
 print(d.groupby(['arm','mode']).excluded.sum().to_string())
 print(d.groupby('mode').excluded.sum())
 print(d.query('mode=="grid" and excluded').groupby('arm').bound.agg(['min','mean','median','max']))
 print(d.query('mode=="grid" and excluded').describe().to_string())
 print(d.query('mode=="grid" and site=="inkoo" and arm=="ordered"')[['month','cap','bound']])
 e=pd.read_csv(bench/'capped_pricing/results/forecast-eval-10.csv').query('method=="capped_path"')
 e=e.merge(df.query('arm=="original" and mode=="grid"'),on=['site','month','cap','n'],validate='1:1')
 assert len(e)==34 and (e.work.isna()|(e.bound<=e.forecast_net+1e-6)).all()
 e[['site','month','cap','status','work','forecast_net','bound']].to_csv(here/'secondary.csv',index=False)
 print(pd.crosstab([e.status,e.work.notna()],e.bound>10.))
if __name__=='__main__':run()
