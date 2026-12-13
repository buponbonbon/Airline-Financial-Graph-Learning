"""Full signed minimax protection count lower bound for fixed reviews."""
from inputs import *
from protect import minimum,top
def curve(w,pre,post,k,hmax):
 # Terms indexed by the amount threshold. Ignore inactive plateaus.
 m=min(hmax,len(w))
 out=np.full(m+1,np.inf)
 if k==0 or not len(w):return np.zeros(m+1)
 order=np.argsort(-w,kind='stable')
 w,pre,post=w[order],pre[order],post[order]
 # Once mass minus the h largest possible reductions exceeds k,
 # no lower threshold can improve the dual for any protection set.
 start=0
 for i in range(0,len(w)+1):
  z=w[i] if i<len(w) else 0.
  if i and z==w[i-1]:continue
  if i==0:out[:]=k*z;continue
  gap=w[:i]-z
  diff=pre[:i]-post[:i]
  gains=gap*diff
  best=np.sort(gains)[::-1][:m]
  values=k*z+pre[:i]@gap-np.r_[0,best.cumsum()]
  out[:len(values)]=np.minimum(out[:len(values)],values)
  out[len(values):]=np.minimum(out[len(values):],values[-1])
  if i>m and pre[:i].sum()-min(m,diff.sum())>=k+1e-8:break
 return out
def two(w,prob,x,first,r,eps,k,cap,hm):
 best=0
 for a in np.arange(11)/10:
  b=np.minimum(x,np.where(first,a,1.-a))
  auto=w[~r]@(2*b-x)[~r]
  groups=[]
  for mark,pi in [(True,a),(False,1.-a)]:
   use=r&(first==mark)
   v=w[use];before=b[use];after=np.minimum(before,eps*prob[use])
   groups.append(curve(v,before,after,k*pi,hm))
  L,U=groups
  # For each allocation to L, find the smallest affordable count in U.
  need=np.searchsorted(-U,auto+L-cap/2-1e-8)
  good=need<len(U)
  val=min(hm+1,int((np.arange(len(L))+need)[good].min(initial=hm+1)))
  best=max(best,val)
 return best
def calc(row):
 _,(c,p,t,q)=get(row.arm,row.site,row.month)
 r=np.load(here/'rosters'/f'{row.tag}.npy')
 w=100.*abs(c)/abs(c).sum()
 prob=(q*(t!=p[:,None])).sum(1)
 h=np.bincount(p).argmax()
 x=(q*((p[:,None]==h)!=(t==h))).sum(1)
 first=(p==h)==(c>0)
 results=[]
 for e in pd.read_csv(here/'forecast.csv').query('tag==@row.tag').itertuples():
  hm=int(e.optimal) if e.feasible else int(r.sum())
  post=e.epsilon*prob[r]
  rem=8.-w[~r]@prob[~r]+1e-8
  gross=minimum(w[r],prob[r],post,e.k,rem)
  g_lb=int(r.sum()+1) if gross is None else len(gross)
  if e.feasible:
   s_lb=two(w,prob,x,first,r,e.epsilon,e.k,row.cap,hm)
   assert max(g_lb,s_lb)<=hm
   status='exact' if max(g_lb,s_lb)==hm else 'interval'
  else:
   # Independently check the all-protected set at each sign law.
   s_lb=0
   for a in np.arange(11)/10:
    b=np.minimum(x,np.where(first,a,1-a))
    val=w[~r]@(2*b-x)[~r]
    for mark,pi in [(True,a),(False,1.-a)]:
     use=r&(first==mark)
     val+=top(w[use],np.minimum(b[use],e.epsilon*prob[use]),e.k*pi)
    if val>row.cap/2+1e-8:s_lb=int(r.sum()+1);break
   status='excluded' if max(g_lb,s_lb)>r.sum() else 'unresolved'
  results.append(dict(key=e.key,gross_lb=g_lb,sign_lb=s_lb,lower=max(g_lb,s_lb),upper=e.optimal,status=status))
 return results
if __name__=='__main__':
 rows=[]
 for row in pd.read_csv(here/'base.csv').itertuples():
  if pd.isna(row.count):continue
  rows.extend(calc(row))
  print(row.tag,rows[-6],flush=True)
  pd.DataFrame(rows).to_csv('bounds.csv',index=False)
