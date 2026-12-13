from refine import *
if __name__=='__main__':
 records=[]
 for r in sample().itertuples():
  if r.arm=='late':continue
  data=read(r);checked=pd.read_csv('checked/'+r.tag+'.csv').iloc[0]
  for pc in (1,5):
   tag=r.tag;eps=pc/100
   split=checked['split_feas'+str(pc)]
   vals=dict(tag=tag,eps=eps,split=split)
   for mode in ('upper','lower'):
    m=Model(data,mode)
    fit,_=m.run(fixed=np.ones(len(m.h),bool),eps=eps,goal='net',ignore_gross=True,seconds=60.)
    assert fit['status']==0
    vals[mode]=fit['net'] if mode=='upper' else 2*fit['obj']
    vals['gross']=fit['gross']
   vals['status']='yes' if vals['upper']<5-1e-6 and vals['gross']<8-1e-6 else 'no' if vals['lower']>5+1e-5 or vals['gross']>8+1e-5 else 'open'
   if split>=0:assert vals['status']=='yes'
   records.append(vals);print(tag,eps,split,vals['status'],flush=True)
   pd.DataFrame(records).to_csv('sensitivity.csv',index=False)
