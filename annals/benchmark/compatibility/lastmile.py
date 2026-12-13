from tighten import *
def trial(row,K):
 tag=row.tag
 data=read(row);P=Projection(data,'upper');m=P.m
 setup(P)
 pick=min(choices(row).values(),key=lambda h:sum(h));m.run(fixed=pick,goal='net',ignore_gross=True)
 if pick.sum()<=K:return
 start=m.last.copy();P.eval(start)
 for q in [1.05,.98,.6]:P.eval(start*q)
 for step in range(4):
  status,dual,sel,z,A=solve(P,K,K,guard=-2e-6,seconds=22,minimum=True)
  print('up',tag,step,status,dual,A,flush=True)
  if sel is None or dual>2.500001:break
  for ix in range(3):
   val=P.eval(z)
   d=m.q*np.maximum(m.w[m.i]-z[m.rev],0.)
   score=np.bincount(m.i,weights=d,minlength=len(m.h))
   h=np.zeros(len(m.h),bool);h[np.argsort(-score)[:K]]=True
   v=val+score[~h].sum()
   print(tag,K,v,flush=True)
   if v<2.5-1e-7 and m.gr0+top(m.w,m.e*~h,1)<8-1e-7:
    np.savez('better/'+tag+'.npz',h=h);return
   m.run(fixed=h,goal='net',ignore_gross=True);z=m.last
  P.eval((z+start)*.5)
if __name__=='__main__':
 for r in sample().itertuples():
  if r.tag=='original-kuopio-4': trial(r,27)
