"""One-failure exact projected dual and a pair of calendar reductions."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
from time import monotonic
from hashlib import sha256

def read(row):
 from inputs import get,here
 _,(c,p,t,q)=get(row.arm,row.site,row.month)
 r=np.load(here/'rosters'/f'{row.tag}.npy')
 assert sha256(b''.join(a.tobytes() for a in (c,p,t,q))).hexdigest()==row.inputs
 assert sha256(r.tobytes()).hexdigest()==row.roster
 return c,p,t,q,r

def compress(dat,mode='upper',extra=0):
 c,p,t,q,r=dat
 q=q/q.sum(axis=1)[:,None]
 w=100.*np.abs(c)/abs(c).sum()
 U=np.unique(p)
 rest=np.setdiff1d(np.unique(t[q>0]),U)
 if len(rest):
  mass=np.array([w@(q*(t==j)).sum(1) for j in rest])
  U=np.r_[U,rest[np.argsort(-mass)[:extra]]]
 outside=len(U)
 has=len(rest)>extra
 L=outside+int(has and mode=='lower')
 proposal=(p[:,None]==U).argmax(1)
 W=np.zeros((len(p),outside+int(has)))
 for j,x in enumerate(U):W[:,j]=(q*(t==x)).sum(1)
 if has:W[:,outside]=(q*(~np.isin(t,U))).sum(1)
 assert np.max(abs(W.sum(1)-1))<1e-11
 S=((np.arange(1<<L)[:,None]>>np.arange(L))&1).astype(float)
 return w,proposal,W,c>0,S

class Model:
 def var(self,n,lb=0.,ub=np.inf,binary=0):
  j=len(self.lo)
  self.lo.extend(np.broadcast_to(lb,n)); self.hi.extend(np.broadcast_to(ub,n));self.binary.extend([binary]*n)
  return np.arange(j,j+n)
 def con(self,terms,rhs):
  b=np.atleast_1d(rhs)
  row=np.arange(len(self.rhs),len(self.rhs)+len(b))
  self.rhs.extend(b)
  for col,coef in terms:
   x,y,z=np.broadcast_arrays(row,col,coef)
   self.I.append(x.ravel());self.J.append(y.ravel());self.V.append(z.ravel())
 def __init__(self,dat,mode='upper',extra=0):
  self.lo=[];self.hi=[];self.binary=[];self.I=[];self.J=[];self.V=[];self.rhs=[]
  self.r=dat[4]
  w,p,W,pos,S=compress(dat,mode,extra)
  L=S.shape[1]
  self.masks=[]
  self.base=np.zeros(len(S));self.hall=[]
  self.net=[];self.S=S
  for ps in (True,False):
   a=np.flatnonzero((~self.r)&(pos==ps))
   if not len(a):continue
   signs=S if ps else 1-S
   self.base+=signs[:,p[a]]@w[a]
   # automatic losses via Hall inequalities
   covered=(S[1:]@(1-signs.T)==0)
   i,j=np.where((W[a,:L]@S[1:].T)>0)
   ids=self.var(len(i))
   self.hall.append((ids,i,j,covered,w[a],np.maximum(0.,1.-(W[a,:L]@S[1:].T)[i,j])))
   self.con([(np.zeros(len(a),int),0.)],w[a])
   self.I.append(len(self.rhs)-len(a)+i);self.J.append(ids);self.V.append(np.ones(len(i)))
   self.net.append((ids,self.hall[-1][-1]))
  # Each eligibility mask needs only one price when at most one failure can survive.
  ids=np.flatnonzero(self.r)
  e=W[ids].copy();e[np.arange(len(ids)),p[ids]]=0
  i,j=np.where(e>0)
  self.w=w[ids];self.e=e.sum(1);self.q=e[i,j];self.i=i
  keys,rev=np.unique(np.stack([pos[ids[i]],p[ids[i]],j],axis=1),axis=0,return_inverse=True)
  self.rev=rev.ravel()
  for ps,u,v in keys:
   signs=S if ps else 1-S
   self.masks.append((signs[:,u]>0)&((signs[:,v]==0) if v<L else True))
  self.masks=np.array(self.masks)
  self.h=self.var(len(ids),0.,1.,1)
  self.y=self.var(len(ids),0.,self.w)
  self.con([(self.y,1.),(self.h,-self.w)],np.zeros(len(ids)))
  self.z=self.var(len(keys))
  self.slack=self.var(len(i))
  self.con([(self.y[i],-1.),(self.z[self.rev],-1.),(self.slack,-1.)],-self.w[i])
  self.eta=self.var(1,lb=-100.)
  self.net.extend([(self.eta,1.),(self.slack,self.q)])
  self.level=self.var(len(S))
  ix,jx=np.where(self.masks)
  self.con([(self.z[ix],1.),(self.level[jx],-1.)],np.zeros(len(ix)))
  start=len(self.rhs)
  self.con([(self.level,1.),(self.eta,-1.)],-self.base)
  for ix,ia,it,cover,ab,beta in self.hall:
   x,y=np.where(cover[it])
   self.I.append(start+y);self.J.append(ix[x]);self.V.append(-np.ones(len(y)))
  self.gr0=float(w[~self.r]@(1-W[np.arange(len(p)),p])[~self.r])
  self.gtheta=self.var(1)
  self.gh=self.var(len(ids))
  self.con([(self.gtheta,-1.),(self.gh,-1.)],-self.w)
  # lower bound on gross use mass multiplier after protection
  self.gz=self.var(len(ids))
  self.con([(self.gh,1.),(self.h,-self.w),(self.gz,-1.)],np.zeros(len(ids)))
 def run(self,eps=0.,cap=5.,seconds=12.,hmin=0,hmax=None,fixed=None,goal='count',guard=1e-6,relax=False,ignore_gross=False):
  # gh_i=(w_i-theta)+; gz_i >= gh_i-w_i h_i.
  t0=monotonic();n=len(self.lo)
  lo,hi,flags=np.array(self.lo,dtype=float),np.array(self.hi,dtype=float),np.array(self.binary)
  if fixed is not None:lo[self.h]=hi[self.h]=fixed;flags[:]=0
  if relax:flags[:]=0
  net=self.net+[(self.y,self.e*eps)]
  length=len(self.rhs);s=len(self.I)
  if not ignore_gross:self.con([(self.gtheta,1.),(self.gh,eps*self.e),(self.gz,(1-eps)*self.e)],8-self.gr0-guard)
  obj=np.zeros(n)
  if goal=='count':self.con(net,cap/2-guard);obj[self.h]=1.
  else:
   for j,v in net:obj[j]=v
  if hmin:self.con([(self.h,-1.)],-hmin)
  if hmax is not None:self.con([(self.h,1.)],hmax)
  mat=coo_matrix((np.concatenate(self.V),(np.concatenate(self.I),np.concatenate(self.J))),shape=(len(self.rhs),n)).tocsc()
  mat.eliminate_zeros()
  con=LinearConstraint(mat,-np.inf,self.rhs)
  del self.rhs[length:]
  for thing in (self.I,self.J,self.V):del thing[s:]
  a=milp(obj,integrality=flags,bounds=Bounds(lo,hi),constraints=con,options={'time_limit':seconds,'mip_rel_gap':0.})
  res={'status':a.status,'sec':round(monotonic()-t0,3),'obj':a.fun,'lb':getattr(a,'mip_dual_bound',None)}
  pick=None
  if a.x is not None:
   self.last=np.maximum(0.,a.x[self.z])
   pick=np.rint(a.x[self.h])>0.
   res.update(self.verify(a.x,pick,eps))
  return res,pick
 def verify(self,x,h,eps):
  # Reconstruct a feasible dual, independently from slacks and solver tolerances.
  from protect import top
  cost=self.base.copy();v=0.
  for ids,i,j,cover,w,beta in self.hall:
   y=np.maximum(0.,x[ids])
   u=np.bincount(i,weights=y,minlength=len(w))
   y*=np.minimum(1.,w/np.maximum(1e-200,u))[i]
   v+=y@beta
   cost-=np.bincount(j,weights=y,minlength=len(cover))@cover
  price=np.maximum(0.,x[self.z]);y=np.minimum(h*self.w,np.maximum(0.,x[self.y]))
  levels=(price[:,None]*self.masks).max(axis=0)
  penalty=(self.e*eps)@y+self.q@np.maximum(0.,self.w[self.i]-y[self.i]-price[self.rev])
  gross=self.gr0+top(self.w,self.e*np.where(h,eps,1.),1)
  return dict(count=int(h.sum()),net=2*(v+(cost+levels).max()+penalty),gross=gross)
