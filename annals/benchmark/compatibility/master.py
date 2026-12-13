from project import *
from protect import top
def solve(P,kmin,kmax,guard=2e-6,eps=0,seconds=12.,fixed=None,minimum=False,seed=None):
 m=P.m;w=m.w;n=len(w);s=len(m.S);C=2.5-guard
 D=Model.__new__(Model)
 D.lo=[];D.hi=[];D.binary=[];D.I=[];D.J=[];D.V=[];D.rhs=[]
 forced=P.force(C)
 if fixed is not None and np.any(forced&~fixed):return 2,kmin,None,None,None
 if forced.sum()>kmax or kmax<kmin:return 2,kmin,None,None,None
 h=D.var(n,forced.astype(float),1.,1) if fixed is None else D.var(n,fixed.astype(float),fixed.astype(float))
 if fixed is None:
  D.con([(h,1.)],kmax);D.con([(h,-1.)],-kmin)
 # gamma affine minorants
 U=P.make_bounds(C)
 z=D.var(len(m.z),0.,U)
 lev=D.var(s);A=D.var(1,0.,C)
 ix,jx=np.where(m.masks)
 D.con([(z[ix],1.),(lev[jx],-1.)],np.zeros(len(ix)))
 for v,p in P.cache:
  D.con([(lev,p),(A,-1.)],-v)
 # Upper bound on cost for every feasible candidate using nonnegative supports.
 # Skip gross feasibility for a lower bound if even an unprotected largest loss cannot bind.
 if m.gr0+max(w)>8-guard:
  t=D.var(1)
  d=D.var(n)
  D.con([(d,-1.),(t,-1.)],-w)
  l=D.var(n)
  D.con([(d,1.),(l,-1.),(h,-w)],np.zeros(n))
  D.con([(t,1.),(d,m.e*eps),(l,m.e*(1-eps))],8-guard-m.gr0)
 # At epsilon=0 eliminate all forced cases and aggregate equal signs.
 keep=(~forced[m.i]) if eps==0 else np.ones(len(m.i),bool)
 if seed is not None:keep &= seed
 if fixed is not None and eps==0:keep &= ~fixed[m.i]
 i=m.i[keep];j=m.rev[keep];q=m.q[keep];p=w[i]
 if eps>0:
  y=D.var(n,0.,w);D.con([(y,1.),(h,-w)],np.zeros(n))
  terms=[(y,eps*m.e)]
 else:terms=[]
 # Perspective lift: when h=0 each term is at least (w-U)+, when h=1 and eps>0 retain y.
 b=np.maximum(0.,p-U[j])
 if eps>0:
  t=D.var(len(i))
  D.con([(z[j],-1.),(t,-1.),(y[i],-1.)],-p)
  D.con([(t,-1.),(h[i],-b)],-b)
 else:
  t=D.var(len(i))
  D.con([(z[j],-1.),(t,-1.),(h[i],-p)],-p)
  D.con([(t,-1.),(h[i],-b)],-b)
 terms.extend([(t,q),(A,1.)])
 if not minimum:D.con(terms,C)
 obj=np.zeros(len(D.lo))
 if minimum:
  for field,coef in terms:obj[field]=coef
 else:obj[h]=1.
 mat=coo_matrix((np.concatenate(D.V),(np.concatenate(D.I),np.concatenate(D.J))),shape=(len(D.rhs),len(obj))).tocsc()
 mat.eliminate_zeros()
 fit=milp(obj,integrality=D.binary,bounds=Bounds(D.lo,D.hi),constraints=LinearConstraint(mat,-np.inf,D.rhs),options={'time_limit':seconds,'mip_rel_gap':0.})
 lb=getattr(fit,'mip_dual_bound',None)
 if fit.x is None:return fit.status,lb,None,None,None
 pick=fit.x[h]>.5;prices=np.maximum(0.,fit.x[z])
 return fit.status,lb,pick,prices,float(fit.x[A][0])
def grow(P,row,start,eps=0.,limit=20.,seed=None,guard=2e-6,verbose=False,stop=None):
 # lower calendar must use outward relaxation; upper calendar uses inner buffer.
 begin=monotonic()
 best=start;lo=int(row.lower) if eps==0 else 0
 choice=None;zchoice=None;val=None
 for it in range(60):
  left=limit-(monotonic()-begin)
  if left<0 or best<=lo:break
  status,lb,h,z,A=solve(P,lo,best-1,guard=guard,eps=eps,seconds=min(left,6))
  if status==2:lo=best;break
  if lb is not None and np.isfinite(lb):lo=max(lo,int(np.ceil(lb-1e-5)))
  if h is None:break
  v,g=P.audit(z,h,eps)
  if verbose:print('try',it,lo,sum(h),v,g,A,round(monotonic()-begin,2),flush=True)
  if v<=5-guard and g<=8-guard+1e-7:
   best=int(h.sum());choice=h;zchoice=z;val=(v,g)
   if stop and best<=stop:break
  elif len(P.cache)>1 and max(abs(P.cache[-1][1]-P.cache[-2][1]))<1e-8:break
 return dict(lb=lo,ub=best,val=val,it=it,sec=round(monotonic()-begin,2)),choice,zchoice

if __name__=='__main__':
 a=pd.read_csv('auto.csv').set_index('tag')
 for r in sample().itertuples():
  if r.lower>=a.loc[r.tag,'split_u']:continue
  P=Projection(read(r),'upper')
  ans,h,z=grow(P,r,int(a.loc[r.tag,'split_u']),limit=10.,verbose=True)
  print(r.tag,ans,flush=True)
