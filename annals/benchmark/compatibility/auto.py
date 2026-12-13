from core import *
from inputs import here
from protect import minimum,top
def sample():
 data=pd.read_csv(here/'forecast.csv').merge(pd.read_csv(here/'bounds.csv'),on='key')
 return data.query('k==1 and epsilon==0 and arm!="quarter"').merge(pd.read_csv(here/'base.csv'),on='tag',suffixes=['_last',''])
def run(row):
 dat=read(row);out=dict(tag=row.tag,old=int(row.optimal),prior_lb=int(row.lower))
 sel={}
 for mode in ['upper','lower']:
  m=Model(dat,mode)
  res,h=m.run(fixed=np.ones(len(m.w)),goal='net',seconds=30)
  assert res['status']==0
  name=mode[0]
  out['auto_'+name]=res['net']
  idx=minimum(m.w,m.e,np.zeros_like(m.e),1,min((5-res['net'])/2,8-m.gr0)-1e-7)
  if idx is not None:
   p=np.zeros(len(h),bool);p[idx]=True
   out['split_'+name]=len(idx);sel[name]=p
  else:out['split_'+name]=None
  out['sec_'+name]=res['sec']
 return out,sel
if __name__=='__main__':
 records=[];Path('split').mkdir(exist_ok=True)
 for r in sample().itertuples():
  ans,p=run(r);records.append(ans)
  print(ans,flush=True)
  np.savez('split/'+r.tag+'.npz',**p)
  pd.DataFrame(records).to_csv('auto.csv',index=False)
