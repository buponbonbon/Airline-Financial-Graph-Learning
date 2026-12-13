from core import *
from auto import sample
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,eye,csr_matrix,diags
class Projection:
 def __init__(self,dat,mode,extra=0):
  self.m=m=Model(dat,mode,extra)
  N=len(m.S)
  # Gamma and automatic Hall deficits, supporting objective evaluated on a finite sign space
  W=[];J=[];Cnt=[];U=[];base=0
  for ids,i,j,cover,w,c in m.hall:
   W.extend(w);U.extend(c);Cnt.append(csr_matrix(cover[j],dtype=float));J.extend(i+base);base+=len(w)
  J=np.array(J)
  self.W=np.array(W)
  self.U=np.array(U)
  self.mat=hstack([vstack(Cnt),csr_matrix((-np.ones(len(J)),(np.arange(len(J)),J)),shape=(len(J),len(W)))],format='csr')
  self.eq=np.r_[np.ones(N),np.zeros(len(W))][None,:]
  self.cache=[]
  self.eval(np.zeros(len(m.z)))
 def eval(self,z):
  m=self.m;cost=m.base.copy();S=len(cost)
  best=np.vstack([m.masks*z[:,None],np.zeros(S)]).max(axis=0)
  a=linprog(np.r_[-cost-best,self.W],A_ub=self.mat,b_ub=self.U,A_eq=self.eq,b_eq=[1.],method='highs-ds',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
  assert a.success,a.message
  gamma=np.maximum(a.x[:S],0);gamma/=gamma.sum()
  val=gamma@cost
  dual=cost+best
  upper=0.
  # Rebuild primal deficits and a feasible majorant from its dual.
  for ids,i,j,cover,w,c in m.hall:
   d=np.zeros(len(w))
   np.maximum.at(d,i,(cover@gamma)[j]-c)
   val-=d@w
   y=np.maximum(-a.ineqlin.marginals[:len(ids)],0.)
   a.ineqlin.marginals=a.ineqlin.marginals[len(ids):]
   mass=np.bincount(i,weights=y,minlength=len(w))
   y*=np.minimum(1.,w/np.maximum(1e-200,mass))[i]
   upper+=y@c
   dual-=np.bincount(j,weights=y,minlength=len(cover))@cover
  upper+=dual.max()
  assert abs(upper-val-gamma@best)<1e-6
  self.cache.append((val,gamma))
  return upper
 def cuts(self):return [(v,self.m.masks@p) for v,p in self.cache]
 def audit(self,z,h,eps):
  m=self.m
  a=self.eval(z)
  # minimum penalty using at most eps*e_i mass with priority to highest gain.
  d=np.maximum(0.,m.w[m.i]-z[m.rev])
  if eps==0:loss=m.q@(d*~h[m.i])
  else:
   order=np.lexsort((-d,m.i));ix=m.i[order]
   c=m.q[order].cumsum()
   start=np.zeros(len(m.h));start[ix[np.r_[True,ix[1:]!=ix[:-1]]]]=np.r_[0,c[:-1]][np.r_[True,ix[1:]!=ix[:-1]]]
   rem=np.maximum(0.,np.where(h,eps,1.)*m.e+start)
   loss=d[order]@np.clip(rem[ix]-c+m.q[order],0,m.q[order])
  from protect import top
  gross=m.gr0+top(m.w,m.e*np.where(h,eps,1.),1)
  return 2*(a+loss),gross
 def make_bounds(self,cap):
  m=self.m;D=len(m.z)
  up=np.full(D,2.*cap)
  for v,p in self.cuts():
   up=np.minimum(up,(cap-v)/np.maximum(1e-15,p))
  return np.maximum(0.,up+1e-8)
 def force(self,cap):
  m=self.m
  forced=np.zeros(len(m.h),bool)
  for v,p in self.cuts():
   d=m.w[m.i]*np.minimum(p[m.rev],m.q)
   np.logical_or.at(forced,m.i,v+d>cap+1e-8)
  return forced
if __name__=='__main__':
 for row in sample().itertuples():
  if row.lower==row.optimal:continue
  st=monotonic()
  P=Projection(read(row),'lower');m=P.m
  print(row.tag,int(row.lower),int(row.optimal),P.force(2.5).sum(),np.round(P.make_bounds(2.5),3),round(monotonic()-st,3),flush=True)
