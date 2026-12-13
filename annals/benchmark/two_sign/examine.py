from pathlib import Path
import pandas as pd,numpy as np,json
here=Path(__file__).resolve().parent
bench=here/'manuscript/benchmark' if (here/'manuscript').exists() else here.parent
def directory(site,arm):
 d=json.loads((here/'paths.json').read_text())
 if arm not in ('original','october'):return here/d['later']/arm
 group={'akaa':'municipal','mynamaki':'municipal','sipoo':'transfer','valkeakoski':'transfer'}.get(site,site)
 return here/d['october' if arm=='october' else group]
def arrays(site,m,arm):
 with np.load(directory(site,arm)/f'{site}-choices.npz') as f:
  use=f['month']==m
  return [f[key][use] for key in ('cents','proposal','targets','posterior')]
def samples():
 tab=pd.read_csv(bench/'forecast_transfer/results/previous-pricing-bounds.csv')
 for site,m,k,l in [('tyreso',10,1,0),('tyreso',10,3,0),('inkoo',11,1,292)]+[(r.site,r.month,r.cap,int(np.ceil(r.lower-1e-6))) for r in tab.query('previous_status=="bounded" and status!="infeasible"').itertuples()]:
  yield site,m,k,l,arrays(site,m,dict(tyreso='october',inkoo='ordered').get(site,'original'))
def task_list():
 for s,m,k,l,args in samples():
  if s=='tyreso':yield ('october',s,m,k),args
 for name in ['original','legacy','recurrence','recurrence_fixed','ordered']:
  for site,months in (dict(akaa=5,mynamaki=5,kuopio=6,tyreso=9,sipoo=11,valkeakoski=11,rusko=11) if name=='original' else dict(inkoo=11,kirkkonummi=11,ylojarvi=11)).items():
   for m in range(10 if name!='original' else 9 if site=='tyreso' else 1,months+1):
    args=arrays(site,m,name)
    assert len(args[0]) and np.allclose(args[-1].sum(axis=1),1.) and np.all(args[-1]>=0.)
    for k in [1,3]:yield (name,site,m,k),args
