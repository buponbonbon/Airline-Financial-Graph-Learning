from tighten import *
# Focused lower search. Drop only terms whose total contribution is nonnegative.
if __name__=='__main__':
 for row in sample().itertuples():
  if row.tag not in ['original-kuopio-4','original-valkeakoski-2','legacy-kirkkonummi-10','recurrence-ylojarvi-11','recurrence_fixed-ylojarvi-11']:continue
  tag=row.tag;P=Projection(read(row),'lower');setup(P)
  m=P.m;h=np.load('checked/'+tag+'.npz')['joint']
  best=int(h.sum())
  lb=int(pd.read_csv('audit1.csv').set_index('tag').loc[tag,'lower'])
  C=2.500002
  a,_=m.run(fixed=h,goal='net',ignore_gross=True,seconds=40.)
  if a['status']==0:
   P.eval(m.last)
   P.eval(m.last*.9)
  for trial in range(6):
   if best<=lb:break
   size=min(len(m.w),[120,180,350,500,850,2000][trial])
   score=m.w*m.e
   keep=h.copy();keep[np.argsort(-score)[:size]]=True
   seed=keep[m.i]&(m.q*m.w[m.i]>(1.e-6 if trial<=3 else 0.))
   maxh=min(best-1,lb+int((best-1-lb)/2))
   status,dual,pick,z,A=solve(P,lb,maxh,guard=-2e-6,seconds=9,minimum=True,seed=seed)
   print('solve',tag,trial,size,maxh,status,dual,A,flush=True)
   if status==2 or (dual is not None and dual>C+1e-6):lb=maxh+1;continue
   if pick is None:continue
   v,g=P.audit(z,pick,0.)
   if v<5.05 and g<8.000001:
    U=Model(read(row),'upper')
    fit,_=U.run(fixed=pick,goal='net',ignore_gross=True,seconds=35.)
    if fit.get('net',10.)<5-1e-8 and fit['gross']<=8-1e-8:
     best=int(pick.sum());h=pick
     if best<min(sum(a) for a in choices(row).values()):np.savez('better/'+tag+'.npz',h=pick)
   if a['status']==0:P.eval((z+m.last)*.5)
  print('final',tag,lb,best,flush=True)
  with open('pressure.csv','a') as f:f.write(f'{tag},{lb},{best}\n')
