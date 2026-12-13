from threshold import components,D
from examine import arrays,here
import pandas as pd
def priced(items,k,a,rho):
 total=0
 for group,prob in [(True,a),(False,D-a)]:
  intercept=0
  slope=k*prob
  events={}
  def update(t,dc,ds):
   c,s=events.get(t,(0,0))
   events[t]=c+dc,s+ds
  for w,g,lo,hi in items:
   if g!=group:continue
   b=min(lo,prob)
   y=min(lo,2*prob-hi)-rho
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
 return 200*total+80*sum(row[0] for row in items)*rho
if __name__=='__main__':
 rows=[]
 for s,m in [('akaa',3),('kuopio',6)]:
  h,items=components(*arrays(s,m,'original'))
  den=D*sum(row[0] for row in items)
  for a in range(11):
   v,r=max((priced(items,1,a*D//10,r*D//1000),r) for r in range(0,101,2))
   rows.append(dict(site=s,month=m,cap=1,period=h,alpha=a/10,rho=r/1000,numerator=str(v),denominator=str(den),bound=v/den))
   print(s,m,a,r,v/den,flush=True)
  pd.DataFrame(rows).to_csv(here/'price.csv',index=False)
