from certify import *
def choices(r):
 d={}
 for folder,key in [('split','u'),('heur','h'),('new','h'),('lower','h'),('better','h')]:
  p=Path(folder+'/'+r.tag+'.npz')
  if p.exists():d[folder]=np.load(p)[key]
 return d
if __name__=='__main__':
 Path('better').mkdir(exist_ok=True)
 for r in sample().itertuples():
  a=pd.read_csv('audit1.csv').set_index('tag')
  if r.tag not in a.index:continue
  lb=int(a.loc[r.tag,'lower'])
  if lb==a.loc[r.tag,'upper']:continue
  print('start',r.tag,flush=True)
  m=Model(read(r),'upper')
  best=r.optimal
  for name,h in choices(r).items():
   if h.sum()>=best:continue
   u,_=m.run(fixed=h,goal='net',seconds=60.,guard=0.)
   if u.get('net',10.)<=5-1e-8:best=int(h.sum())
  for trial in range(3):
   if best<=lb:break
   lo,sec,rep,last=lower_bound(r,int(best),limit=(60 if trial==0 else 35),prev=lb,verbose=True)
   print('refined',r.tag,lo,best,sec,flush=True)
   lb=lo
   if last is None:break
   h=last[0]
   res,_=m.run(fixed=h,goal='net',seconds=45.,guard=0.)
   if res.get('net',10)>5-1e-8:break
   np.savez('better/'+r.tag+'.npz',h=h)
   best=int(h.sum())
  print('DONE',r.tag,lb,best,flush=True)
  with open('refined.csv','a') as f:f.write(f'{r.tag},{lb},{best}\n')
