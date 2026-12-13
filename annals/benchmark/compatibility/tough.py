from certify import *
def polish(row,limit=100.):
 tag=row.tag; P=Projection(read(row),'upper')
 setup(P)
 data=np.load('heur/'+tag+'.npz')
 h=data['h'];z=data['z']
 if not len(z):
  P.m.run(fixed=h,goal='net');z=P.m.last
 seed=[z,np.zeros_like(z)]
 for pos in [0,1]:
  seed.append(P.make_bounds(2.5)*(.05 if pos else .25))
 best=int(sum(h));t0=monotonic()
 def add(z):
  nonlocal best,h
  a=P.eval(z)
  pick=propose(P,z,a)
  if pick is not None and pick.sum()<best:
   best=int(pick.sum());h=pick
   np.savez('new/'+tag+'.npz',h=h,z=z)
   print('new',tag,best,round(monotonic()-t0,1),flush=True)
 for z in seed:add(z)
 for trial in range(16):
  if monotonic()-t0>limit:break
  status,lb,pick,z,A=solve(P,int(row.lower),best-1,guard=1e-7,seconds=max(1,min(25,limit-monotonic()+t0)),minimum=True)
  print('test',tag,trial,best,status,lb,A,round(monotonic()-t0,1),flush=True)
  if status==2 or (lb is not None and lb>2.5):break
  if pick is None:continue
  add(z)
  res,_=P.m.run(fixed=pick,goal='net',seconds=12.)
  if res['status']==0:add(P.m.last)
 print('finish',tag,best,flush=True)
if __name__=='__main__':
 Path('new').mkdir(exist_ok=True)
 for tag,limit in [('original-rusko-2',10),('original-mynamaki-3',110),('original-kuopio-4',55),('recurrence_fixed-ylojarvi-11',40),('legacy-kirkkonummi-10',35)]:
  polish(next(sample().query('tag==@tag').itertuples()),limit)
