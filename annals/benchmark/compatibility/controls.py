from refine import *
from protect import greedy
def methods(r,data):
 c,p,t,q,review=data
 with np.load('checked/'+r.tag+'.npz') as d:out={x:d[x] for x in d.files}
 n=sum(out['joint']);w=100*abs(c[review])/sum(abs(c));e=(q[review]*(p[review,None]!=t[review])).sum(1)
 out['previous']=oldsel(r,0.)
 for key,score in [('amount',w),('money',w*e),('probability',e),('greedy',None)]:
  idx=greedy(w,e,e*0,1,r.budget) if key=='greedy' else np.argsort(-score,kind='stable')
  h=np.zeros(len(w),bool);h[idx[:n]]=True
  assert h.sum()==n
  out[key]=h
 return out
if __name__=='__main__':
 Path('controls').mkdir(exist_ok=True)
 for r in sample().itertuples():
  path=Path('controls/'+r.tag+'.csv')
  if path.exists() and pd.read_csv(path).n.iloc[0]==pd.read_csv('checked/'+r.tag+'.csv').joint.iloc[0]:continue
  data=read(r);picks=methods(r,data); U=Model(data,'upper');L=None;rec=[]
  for key,h in picks.items():
   if key in ('joint','previous','split'):continue
   res,_=U.run(fixed=h,goal='net',seconds=90.,ignore_gross=True)
   assert res['status']==0
   u=res['net'];g=res['gross'];lb=None
   outcome='yes' if u<5-1e-7 and g<8-1e-7 else 'no' if g>8+1e-6 else 'open'
   if outcome=='open':
    if L is None:L=Model(data,'lower')
    res,_=L.run(fixed=h,goal='net',seconds=90.,ignore_gross=True)
    assert res['status']==0
    lb=2*res['obj']
    if lb>5+1e-6:outcome='no'
   rec.append(dict(tag=r.tag,method=key,n=sum(h),upper=u,gross=g,lower_if_needed=lb,result=outcome))
  pd.DataFrame(rec).to_csv(path,index=False)
  print(r.tag,[d['result'] for d in rec],flush=True)
