from project import *
from protect import minimum,top
from types import SimpleNamespace
from inputs import here
def initial(P,eps=0.,guard=1e-7):
 m=P.m
 net=2*P.autocost
 D=min((5-net)/2,8-m.gr0)-guard
 ids=minimum(m.w,m.e,m.e*eps,1,D)
 if ids is None:return None
 h=np.zeros(len(m.w),bool);h[ids]=True
 return h
def propose(P,z,cost,eps=0.,guard=2e-7):
 m=P.m
 rem=2.5-guard-cost
 if rem<0:return None
 v=np.maximum(m.w[m.i]-z[m.rev],0.)
 d=np.bincount(m.i,weights=m.q*v,minlength=len(m.w))
 if eps:
  order=np.lexsort((-v,m.i));ix=m.i[order];q=m.q[order]
  cumul=np.cumsum(q);before=cumul-q;first=np.r_[True,np.diff(ix)>0]
  start=np.zeros(len(m.w));start[ix[first]]=before[first]
  kept=np.clip(start[ix]+eps*m.e[ix]-before,0,q)
  dpost=np.bincount(ix,weights=kept*v[order],minlength=len(m.w))
 else:dpost=np.zeros_like(d)
 if dpost.sum()>rem:return None
 rank=np.argsort(-(d-dpost))
 num=np.searchsorted(np.r_[0,(d-dpost)[rank].cumsum()],d.sum()-rem)
 h=np.zeros(len(m.w),bool);h[rank[:num]]=True
 if m.gr0+top(m.w,m.e*np.where(h,eps,1.),1)>8.-guard:return None
 return h
def improve(P,old,eps=0.,guard=2e-7,extra=False):
 m=P.m
 best=len(m.h)+1 if old is None else int(sum(old))
 choice=old;zbest=None;trace=[]
 candidates=[]
 def test(z):
  nonlocal best,choice,zbest
  cost=P.eval(z)
  h=propose(P,z,cost,eps,guard)
  if h is None:return None
  if sum(h)<best:
   best=sum(h);choice=h;zbest=z.copy();trace.append(int(best))
  return h
 initial_h=initial(P,eps)
 if initial_h is not None:
  if sum(initial_h)<=best:
   choice=initial_h;best=int(sum(choice));trace.append(best)
  candidates.append(initial_h)
 # Fixed-set prices as starting points, including scalar-threshold limit.
 test(np.zeros(len(m.z)))
 if best==0:return choice,zbest,trace
 if extra:
  upper=P.make_bounds(2.5)
  for t in [.01,.05,.1,.2,.4,.65]:
   h=test(upper*t)
   if h is not None:candidates.append(h)
 if choice is not None:candidates.append(choice)
 seen=set()
 while candidates and len(seen)<(10 if extra else 3):
  b=candidates.pop()
  if b.tobytes() in seen:continue
  seen.add(b.tobytes())
  info,_=m.run(eps=eps,fixed=b,goal='net',guard=guard)
  if info['status']!=0:continue
  z=m.last
  h=test(z)
  if h is not None and sum(h)<sum(b):candidates.append(h)
  if extra:
   for t in [.25,.50,.75,.95,1.05,1.2]:
    h=test(t*z)
    if h is not None and sum(h)<sum(b):candidates.append(h)
 return choice,zbest,trace

def oldsel(row,eps):
 masks=np.load(here/'selections.npz')
 key=row.tag+'-1-'+str(int(100*eps))+'-optimal'
 if key not in masks:return None
 return masks[key][np.load(here/'rosters'/f'{row.tag}.npy')]
def main():
 Path('heur').mkdir(exist_ok=True)
 stats=[]
 for row in sample().itertuples():
  if row.lower==row.optimal:continue
  P=Projection(read(row),'upper')
  P.autocost=P.eval(np.zeros(len(P.m.z)))
  h,z,trace=improve(P,oldsel(row,0.),extra=row.kind=='signed')
  print(row.tag,int(row.optimal),sum(h),trace,flush=True)
  np.savez('heur/'+row.tag+'.npz',h=h,z=z if z is not None else [])
if __name__=='__main__':main()
