from close_zero import *
from itertools import product
def cuts(c,p,t,q):
 w=100*abs(c)/abs(c).sum()
 unique=np.unique(p)
 faces=[]
 for pattern in product((0,1),repeat=len(unique)):
  src=np.array(pattern)[np.searchsorted(unique,p)]
  dst=np.isin(t,unique[np.array(pattern,dtype=bool)])
  d=(src[:,None]-dst)*np.sign(c)[:,None]
  faces.append(d)
  faces.append(-d)
 for j,a in enumerate(faces):
  for b in faces[:j]:
   diff=a-b
   order=np.argsort(-diff,axis=1)
   mass=np.take_along_axis(q,order,axis=1)
   better=np.take_along_axis(diff,order,axis=1)
   prev=mass.cumsum(1)-mass
   for prob in np.arange(1,20)/20:
    picked=np.minimum(mass,np.maximum(0.,prob-prev))
    yield 2*w*((b*q).sum(axis=1)+(better*picked).sum(axis=1))
def refine(arm,s,m):
 c,p,t,q=arrays(s,m,arm)
 n=len(c)
 w=100*abs(c)/abs(c).sum()
 A,b=base(w)
 risk=Risk(c,p,t,q,1.)
 gross=risk.gross
 R=np.vstack((np.c_[A,np.zeros(len(A))],np.r_[-gross,0]))
 ub=np.r_[b,8.-gross.sum()]
 Y=np.array(list(cuts(c,p,t,q)))
 print(s,n,Y.shape,flush=True)
 for it in range(150):
  fit=linprog(np.r_[np.zeros(n),1.],A_ub=csr_matrix(R),b_ub=ub,bounds=[(0,1)]*n+[(0,None)],method='highs')
  assert fit.success
  r=fit.x[:-1]
  vals=Y@(1.-r)
  if fit.fun>5.000001 or vals.max()<=fit.fun+1e-8:break
  batch=Y[np.argsort(-vals)[:8]]
  R=np.vstack((R,np.c_[-batch,-np.ones(len(batch))]))
  ub=np.r_[ub,-batch.sum(axis=1)]
 print(s,'steps',it,'LP',fit.fun,flush=True)
 result=dict(site=s,month=m,arm=arm,pair_lower=fit.fun)
 if fit.fun<=5.000001:
  for it in range(12):
   opt=milp(np.r_[np.zeros(n),1.],integrality=np.r_[np.ones(n),0.],bounds=Bounds(0.,np.r_[np.ones(n),np.inf]),constraints=LinearConstraint(csr_matrix(R),-np.inf,ub),options={'time_limit':6.,'mip_rel_gap':.00001})
   d=getattr(opt,'mip_dual_bound',None)
   result['lower']=d
   print('ILP',it,d,opt.fun,flush=True)
   if d is None or d>5.000001 or opt.x is None:break
   roster=opt.x[:-1]>.5
   net,g,v=risk.metrics(roster)
   if net<=5:
    result['net'],result['gross']=signed_eval(c,p,t,q,roster)
    result.update(work=int(roster.sum()),value=v)
    np.save(here/'zero-candidates'/f'{s}-{m}.npy',roster)
    break
   vals=Y@(~roster)
   if vals.max()<5.:break
   batch=Y[np.argsort(-vals)[:8]]
   R=np.vstack((R,np.c_[-batch,-np.ones(len(batch))]))
   ub=np.r_[ub,-batch.sum(axis=1)]
 return result
if __name__=='__main__':
 rows=[]
 for key in [('original','mynamaki',3),('legacy','kirkkonummi',11)]:
  rows.append(refine(*key))
  pd.DataFrame(rows).to_csv('refine.csv',index=False)
