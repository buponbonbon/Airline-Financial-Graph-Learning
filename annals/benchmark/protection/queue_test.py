"""A single advance order for all residual risk tolerances, k=1 and epsilon=0."""
from inputs import *
from protect import top,greedy
def make(w,p,k=1,eps=0.):
 n=len(w)
 opt=np.full(n+1,np.inf)
 levels=sorted(set([min(n,2**j) for j in range(n.bit_length()+1)]))
 chosen={}
 for z in np.unique(np.r_[0.,w]):
  value=p*np.maximum(w-z,0.)
  order=np.argsort(-value,kind='stable')
  cost=k*z+value.sum()-(1.-eps)*np.r_[0,value[order].cumsum()]
  for j in levels:
   if cost[j]<opt[j]:chosen[j]=order[:j].copy()
  opt=np.minimum(opt,cost)
 used=np.zeros(n,dtype=bool)
 seq=[]
 for j in levels:
  ix=chosen[j]
  new=ix[~used[ix]]
  used[new]=True
  seq.extend(new[np.argsort(-w[new],kind='stable')])
 assert len(set(seq))==n
 return np.minimum.accumulate(opt),np.array(seq)
def ratio(w,p,opt,order,k=1,eps=0.):
 n=len(w)
 bysize=np.argsort(-w,kind='stable')
 vals=w[bysize];prob=p[bysize].copy()
 inv=np.argsort(bysize)
 prefix=np.zeros(n+1)
 for i in range(n+1):
  if i:prob[inv[order[i-1]]]*=eps
  cum=prob.cumsum()
  idx=cum.searchsorted(k)
  prefix[i]=prob[:idx]@vals[:idx]
  if idx<n:prefix[i]+=vals[idx]*(k-(cum[idx-1] if idx else 0.))
 assert (prefix>=opt-1e-8).all()
 counts=np.searchsorted(-np.minimum.accumulate(prefix),-opt[1:]-1e-9)
 assert counts.max()<=n
 j=(counts/np.arange(1,n+1)).argmax()
 return int(j+1),int(counts[j]),counts[j]/(j+1),int(sum(counts>np.arange(1,n+1)))
def run():
 rows=[]
 for row in pd.read_csv(here/'base.csv').itertuples():
  if row.arm in ('quarter','late'):continue
  _,(c,p,t,q)=get(row.arm,row.site,row.month)
  r=np.load(here/'rosters'/f'{row.tag}.npy')
  assert sha256(r.tobytes()).hexdigest()==row.roster
  w=abs(c[r])*100./abs(c).sum()
  x=(q[r]*(p[r,None]!=t[r])).sum(1)
  opt,seq=make(w,x)
  g=greedy(w,x,np.zeros_like(x),1,0.)
  g=np.r_[g,np.setdiff1d(np.arange(len(w)),g)].astype(int)
  orders={'doubling':seq,'greedy':g}
  for rule,score in [('amount',w),('money',w*x),('probability',x)]:
   orders[rule]=np.argsort(-score,kind='stable')
  for rule,order in orders.items():
   h,rank,loss,misses=ratio(w,x,opt,order)
   if rule=='doubling':assert loss<4
   rows.append(dict(tag=row.tag,rule=rule,n=len(w),h=h,prefix=rank,ratio=loss,misses=misses))
  print(row.tag,flush=True)
  pd.DataFrame(rows).to_csv(here/'queue.csv',index=False)
 print(pd.DataFrame(rows).groupby('rule').ratio.agg(['median','max']))
if __name__=='__main__':run()
