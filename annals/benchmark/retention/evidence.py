"""Robust validation at fixed joint lists. Use with compatibility and protection on PYTHONPATH."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from project import Projection
from core import read,compress,Model
from auto import sample
from protect import top
def groupdat(data,mode):
 w,p,W,pos,S=compress(data,mode);r=data[-1]
 n=len(p[r]);Q=W[r].copy();Q[np.arange(n),p[r]]=0.
 g,group=np.unique(np.stack([pos[r],p[r]],axis=1),axis=0,return_inverse=True)
 group=group.ravel()
 return w[r],Q,group,g
class Test:
 def __init__(self,data,mode,h):
  self.pr=pr=Projection(data,mode);self.h=h;self.m=m=pr.m
  w,Q,G,g=groupdat(data,mode);self.w=w;self.Q=Q;self.G=G
  self.idx=np.full([len(g),Q.shape[1]],-1,dtype=int)
  self.idx[G[m.i],np.where(Q>0)[1]]=m.rev
  self.ids=ix=self.idx[G]
  assert (ix[Q>0]==m.rev).all()
  self.live=~h
  self.e=Q.sum(1)
  assert np.allclose(self.e,m.e)
  self.gross=m.gr0+top(w,self.e*~h,1)
 def cost(self,z,b):
  m=self.m;idx=self.ids
  k=np.bincount(m.i,weights=m.q*np.maximum(0.,self.w[m.i]-z[m.rev]),minlength=len(self.w))*self.live
  u=self.w*(self.Q*b[idx]).sum(axis=1)+self.e*self.live*np.maximum(0.,np.where(idx>=0,self.w[:,None]*(1-b[idx])-z[idx],0.).max(1))
  assert np.min(u-k)>-1e-8
  return k,np.maximum(u-k,0.)
 def keep(self,z,b,guard=1.e-7):
  k,d=self.cost(z,b);base=self.pr.eval(z)+k.sum()
  order=np.argsort(d,kind='stable')
  n=int(np.searchsorted(np.r_[0.,np.cumsum(d[order])]+base,2.5-guard,'right')-1)
  if n<0:return None
  keep=np.ones(len(k),bool);keep[order[:n]]=False
  return keep,2*(base+d[~keep].sum())
 def lp(self,keep):
  m=self.m;w=self.w;N=len(w);ix=self.ids
  active=self.live&(~keep)
  i,j=np.where((ix>=0)&active[:,None]);rev=ix[i,j]
  known=keep[m.i]&self.live[m.i]
  groups=np.bincount(m.rev,weights=m.q*w[m.i]*(~keep[m.i]),minlength=len(m.z))
  for it in range(80):
   a=Model.__new__(Model)
   a.lo=[];a.hi=[];a.binary=[];a.I=[];a.J=[];a.V=[];a.rhs=[]
   z=a.var(len(m.z),0.,max(w));b=a.var(len(m.z),0.,1.)
   U=a.var(N);K=a.var(sum(known));lev=a.var(len(m.S));D=a.var(1,lb=-100.)
   for v,y in self.pr.cache:a.con([(lev,y),(D,-1.)],-v)
   k,l=np.where(m.masks);a.con([(z[k],1.),(lev[l],-1.)],np.zeros(len(k)))
   a.con([(z[rev],-1.),(b[rev],-w[i]),(U[i],-1.)],-w[i])
   a.con([(K,-1.),(z[m.rev[known]],-1.)],-w[m.i[known]])
   obj=np.zeros(len(a.lo));obj[U]=self.e*active;obj[K]=m.q[known];obj[b]=groups;obj[D]=1.
   A=coo_matrix((np.concatenate(a.V),(np.concatenate(a.I),np.concatenate(a.J))),shape=(len(a.rhs),len(a.lo))).tocsc()
   ans=linprog(obj,A_ub=A,b_ub=a.rhs,bounds=np.stack([a.lo,a.hi],1),method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
   assert ans.success,ans.message
   zz=np.maximum(0.,ans.x[z]);bb=np.clip(ans.x[b],0.,1.)
   k,d=self.cost(zz,bb)
   out=self.pr.eval(zz)+k.sum()+d[~keep].sum()
   if out-ans.fun<1e-8:
    assert out>=ans.fun-1e-7
    return 2*ans.fun,2*out,zz,bb
  raise ValueError('cut limit')
def run(path,out):
 path=Path(path);out=Path(out);out.mkdir(exist_ok=True)
 results=pd.read_csv(path/'results.csv').set_index('tag')
 prices=json.load(open(path/'prices.json'));records=[];witness={}
 for row in sample().itertuples():
  key=row.tag
  if key.startswith('late'):continue
  dat=read(row);h=np.load(path/'checked'/(key+'.npz'))['joint'].astype(bool)
  a=results.loc[key];assert h.sum()==a.joint
  r={'tag':key,'m':len(h),'checks':int(h.sum()),'separate_net':a.split_on_joint,'full_upper':a.net}
  w,Q,_,_=groupdat(dat,'upper')
  sep=a.auto_hi+2*top(w,Q.sum(axis=1)*~h,1)
  assert abs(sep-(a.split_on_joint+a.auto_hi-a.auto_lo))<1e-7 and a.gross<8 and a.automatic>=40
  r['separate_net']=sep
  if sep<5.-1.e-7:
   r.update(rows=0,verified_upper=sep)
  else:
   T=Test(dat,'upper',h);assert abs(T.gross-a.gross)<1e-6
   z=np.array(prices[key]);b=np.zeros_like(z)
   cand=T.keep(z,b)
   assert cand is not None
   keep,val=cand;r.update(rows_initial=sum(keep))
   no=np.zeros_like(h);lo,hi,z0,b0=T.lp(no);r.update(pool_upper=hi)
   if hi<5-2.e-7:keep,val,z,b=no,hi,z0,b0
   low=Test(dat,'lower',h)
   L,H,_,_=low.lp(no);r.update(pool_lower=L)
   assert L<=hi+1.e-6
   for j in range(15):
    if not keep.any():break
    _,_,zz,bb=T.lp(keep)
    k2,v2=T.keep(zz,bb)
    if k2.sum()>=keep.sum():break
    keep,val,z,b=k2,v2,zz,bb
   r.update(rows=int(keep.sum()),verified_upper=val)
   witness[key]=dict(z=z.tolist(),b=b.tolist(),indices=np.where(keep)[0].tolist())
  records.append(r);print(r,flush=True)
  pd.DataFrame(records).to_csv(out/'retention.csv',index=False)
  json.dump(witness,open(out/'prices7.json','w'),indent=1)
if __name__=='__main__':run(*sys.argv[1:])
