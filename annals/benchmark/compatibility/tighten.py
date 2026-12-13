from refine import *
def run(r):
 data=read(r);P=Projection(data,'lower');setup(P)
 tag=r.tag
 upper=pd.read_csv('checked/'+tag+'.csv').joint.iloc[0]
 lb=int(pd.read_csv('audit1.csv').set_index('tag').loc[tag,'lower'])
 C=2.500002
 print('init',tag,lb,upper,sum(P.force(C)),flush=True)
 # Obtain gamma at the full projection of the candidate; reuse it to strengthen the count relaxation.
 h=np.load('checked/'+tag+'.npz')['joint']
 fit,_=P.m.run(fixed=h,goal='net',ignore_gross=True,seconds=35.)
 if fit['status']==0:P.eval(P.m.last)
 for ix in range(2):
  upperz=P.make_bounds(C)
  if sum(P.force(C))>=upper:break
  P.eval(upperz)
  if fit['status']==0:P.eval(P.m.last*(.7 if ix==0 else 1.25))
  for j in np.argsort(-upperz):
   if sum(P.force(C))>=upper:break
   if upperz[j]>max(P.m.w):continue
   v=np.zeros_like(upperz);v[j]=upperz[j]
   P.eval(v)
  print('force',tag,sum(P.force(C)),flush=True)
 lb=max(lb,int(sum(P.force(C))))
 for trial in range(6):
  if lb>=upper:break
  status,dual,pick,z,A=solve(P,lb,upper-1,guard=-2e-6,seconds=22,minimum=True)
  print('test',tag,trial,status,dual,A,flush=True)
  if status==2 or (dual is not None and dual>C+1e-6):lb=upper;break
  if pick is None:break
  v,g=P.audit(z,pick,0.)
  if v<5.+5e-6 and g<8+5e-6:
   m=Model(data,'upper')
   a,_=m.run(fixed=pick,goal='net',seconds=45.,ignore_gross=True)
   if a.get('net',10.)<=5-1e-8 and a['gross']<=8-1e-8:
    upper=int(sum(pick));np.savez('better/'+tag+'.npz',h=pick)
   else:break
  if fit['status']==0:P.eval((z+P.m.last)*.5)
  if status==1 and dual is None:break
 print('end',tag,lb,upper,flush=True)
 with open('tightened.csv','a') as f:f.write(f'{tag},{lb},{upper}\n')
if __name__=='__main__':
 for r in sample().itertuples():
  if r.tag in set(pd.read_csv('audit1.csv').query('upper>lower').tag):
   run(r)
