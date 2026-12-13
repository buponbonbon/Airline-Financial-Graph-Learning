from project import *
from protect import top
def ranksolve(P,kmin,kmax,guard=2e-6,eps=0,seconds=12.,fixed=None,minimum=False,seed=None,mark=None,free=None,L=None,pairs=None):
 m=P.m;w=m.w;n=len(w);s=len(m.S);C=2.5-guard
 D=Model.__new__(Model)
 D.lo=[];D.hi=[];D.binary=[];D.I=[];D.J=[];D.V=[];D.rhs=[]
 forced=mark.copy()
 if fixed is not None and np.any(forced&~fixed):return 2,kmin,None,None,None
 if forced.sum()>kmax or kmax<kmin:return 2,kmin,None,None,None
 h=D.var(n,forced.astype(float),(forced|free).astype(float),1) if fixed is None else D.var(n,fixed.astype(float),fixed.astype(float))
 if fixed is None:
  D.con([(h,1.)],kmax);D.con([(h,-1.)],-kmin)
 for i,j in pairs:D.con([(h[i],-1.),(h[j],1.)],0.)
 # gamma affine minorants
 U=P.make_bounds(C)
 z=D.var(len(m.z),L,U)
 lev=D.var(s);A=D.var(1,0.,C)
 ix,jx=np.where(m.masks)
 D.con([(z[ix],1.),(lev[jx],-1.)],np.zeros(len(ix)))
 for v,p in P.cache:
  D.con([(lev,p),(A,-1.)],-v)
 # Upper bound on cost for every feasible candidate using nonnegative supports.
 # Skip gross feasibility for a lower bound if even an unprotected largest loss cannot bind.
 if False: # omit gross entirely for this necessary test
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
  D.con([(z[j],-1.),(t,-1.),(h[i],-np.maximum(0.,p-L[j]))],-p)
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
