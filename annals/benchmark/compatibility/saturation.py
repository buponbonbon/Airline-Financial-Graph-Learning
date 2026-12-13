"""Test whether all amount-prefix maxima can be routed under an automatic maximizer.
At k=1, epsilon=0 we can aggregate unprotected wrong alternatives by value group and eligibility."""
from project import *
from scipy.sparse import block_diag
from protect import top
def simultaneous(P,h):
 m=P.m
 # Wrong-alternative capacities already sum to each unprotected e_i.
 mask=(~h[m.i])
 ix=m.i[mask];q=m.q[mask];d=m.rev[mask]
 values,group=np.unique(-m.w[ix],return_inverse=True)
 src=np.bincount(group,weights=q)
 quotas=np.minimum(src,np.maximum(0.,1.-np.r_[0.,src.cumsum()[:-1]]))
 assert abs(-values@quotas-top(m.w,m.e*~h,1))<1.e-8
 active=quotas[group]>0
 pairs,num=np.unique(np.c_[group[active],d[active]],axis=0,return_inverse=True)
 weights=np.bincount(num,weights=q[active]);bins,keys=pairs.T
 # Variables in order gamma, deficits, group-to-class, class-to-sign.
 n=P.mat.shape[1];s=len(m.S);b=len(quotas);g=len(m.z)
 i,j=np.where(m.masks)
 x=n+np.arange(len(weights));y=n+len(x)+np.arange(len(i));size=n+len(x)+len(y)
 def mat(nrow,rows,cols,values):
  return coo_matrix((np.broadcast_to(values,len(rows)),(rows,cols)),shape=(nrow,size)).tocsr()
 mass=np.arange(s)
 eq=vstack([mat(1,np.zeros(s,int),mass,1.),mat(b,bins,x,1.),mat(g,keys,x,1.)-mat(g,i,y,1.)])
 rhs=np.r_[1.,quotas,np.zeros(g)]
 cap=mat(s,j,y,1.)-mat(s,mass,mass,1.)
 ub=vstack([hstack([P.mat,csr_matrix((P.mat.shape[0],size-n))]),cap]);bound=np.r_[P.U,np.zeros(s)]
 obj=np.r_[-m.base,P.W,np.zeros(size-n)]
 res=linprog(obj,A_ub=ub,b_ub=bound,A_eq=eq,b_eq=rhs,bounds=np.c_[np.zeros(size),np.r_[np.full(n,np.inf),weights,np.full(len(y),np.inf)]],method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if res.status==2:return np.nan,np.nan
 assert res.success,res.message
 err=max(abs(eq@res.x-rhs).max(),(ub@res.x-bound).max(),(res.x[x]-weights).max(),-res.x.min())
 assert err<1.e-7
 return -2*res.fun,err
if __name__=='__main__':
 data=[];table=pd.read_csv('results.csv').set_index('tag');frozen=np.load('frozen.npz')
 for row in sample().itertuples():
  tag=row.tag;r=table.loc[tag];dat=read(row)
  ans=dict(tag=tag,reduced=r.joint<r.split,gap_floor=r.split_on_joint-r.net)
  for mode in ['lower','upper']:
   P=Projection(dat,mode)
   best,err=simultaneous(P,frozen[tag+'__joint'])
   ans[mode+'_max_auto']=best;ans[mode+'_residual']=err
   assert not np.isfinite(best) or best<=r.auto_hi+1e-6
  if ans['gap_floor']>1e-6 or not np.isfinite(best) or best<r.auto_lo-1e-6:lab='incompatible'
  elif ans['lower_max_auto']>=r.auto_hi-1e-7:lab='compatible'
  else:lab='open'
  if lab=='compatible':assert ans['gap_floor']<1e-6
  ans['status']=lab
  print(tag,lab,ans['gap_floor'],r.auto_lo-best,flush=True)
  data.append(ans);pd.DataFrame(data).to_csv('saturation.csv',index=False)
