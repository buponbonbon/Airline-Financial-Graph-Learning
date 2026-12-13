import pandas as pd,numpy as np
a=pd.read_csv('forecast.csv');b=pd.read_csv('replay.csv')
for name,d in [('monthly',a[~a.arm.isin(['late','quarter'])]),('late',a[a.arm=='late']),('quarter',a[a.arm=='quarter'])]:
 print(name)
 for (k,e),v in d.groupby(['k','epsilon']):
  t=v[v.feasible]
  print(k,e,'passed',len(t),'median h, share %.1f %.3f'%(t.optimal.median(),(t.optimal/t['count']).median()),'totals',t[['optimal','amount','probability','money','best_static','greedy','best_control']].sum().to_list(),'wins',[(t.optimal<t[i]).sum().item() for i in ['amount','money','best_static','greedy','best_control']])
 print(b[b.tag.isin(d.tag)].groupby(['k','rule']).passes.sum().unstack())
 print(b[b.tag.isin(d.tag)&(b.k==1)&(b.rule=='optimal')].groupby('site').passes.agg(['sum','count']))
if __name__=='__main__':
 tab=a.merge(pd.read_csv('bounds.csv'),on='key')
 print(tab.assign(batch=tab.arm.where(tab.arm.isin(['late','quarter']),'main')).groupby(['batch','epsilon','k']).status.value_counts().unstack())
