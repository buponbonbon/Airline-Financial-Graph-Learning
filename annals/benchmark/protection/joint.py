from inputs import *
from protect import minimum,top
from quantile_review import deciles
from time import monotonic
from scipy.sparse import diags,eye,hstack,vstack
def fit(row,seconds=32.):
 _,(c,p,t,q)=get(row.arm,row.site,row.month)
 n=len(c)
 risk=Risk(c,p,t,q,1.)
 w=risk.absval
 prob=risk.gross/w
 orig=np.load(here/'rosters'/f'{row.tag}.npy')
 assert sha256(orig.tobytes()).hexdigest()==row.roster
 current=orig.copy()
 mask=np.load(here/'selections.npz')[row.tag+'-1-0-optimal']
 before=best=int(mask.sum())
 b=len(risk.buckets)
 width=3*n+1+b
 rid,hid,sid,z,bid=np.arange(n),n+np.arange(n),2*n+np.arange(n),3*n,3*n+1+np.arange(b)
 small=[];rhs=[]
 def add(cols,coefs,limit):
  a=np.zeros(width)
  for col,coef in zip(cols,coefs):a[col]=coef
  small.append(a);rhs.append(limit)
 for group in deciles(c):
  add([group],[1],orig[group].sum())
  add([group],[-1],-float(orig[group].sum()))
 add([rid],[w],w@orig+1e-9)
 add([rid,sid,z],[-risk.gross,prob,1],8.-risk.gross.sum())
 add([rid,sid,z,bid],[-risk.linear_risk,2*prob,2.,1],5.-risk.linear_risk.sum()-1e-7)
 add([hid],[1],best-1)
 id_cap=len(rhs)-1
 # h <= r. Slack >= amount*(r-h)-z.
 rows=vstack([hstack([-eye(n),eye(n),csr_matrix((n,n+1+b))]),hstack([diags(w),diags(-w),-eye(n),-np.ones((n,1)),csr_matrix((n,b))])])
 visited=set()
 def cut(j,alpha):
  if alpha is None or (j,alpha) in visited:return False
  v,d=risk.buckets[j].cut(alpha)
  add([rid,bid[j]],[d,-1.],-v)
  visited.add((j,alpha))
  return True
 for j,buck in enumerate(risk.buckets):
  for trial in [orig,np.zeros(n),np.ones(n)]:cut(j,buck.separation(trial)[1])
  cut(j,0.);cut(j,1.)
 start=monotonic();lb=0
 status='bounded'
 for rep in range(30):
  left=seconds-(monotonic()-start)
  if left<=0.:break
  mat=vstack([rows,csr_matrix(np.array(small))])
  opt=milp(np.r_[np.zeros(n),np.ones(n),np.zeros(n+1+b)],integrality=np.r_[np.ones(2*n),np.zeros(n+1+b)],bounds=Bounds(0.,np.r_[np.ones(2*n),np.full(n+1+b,np.inf)]),constraints=LinearConstraint(mat,-np.inf,np.r_[np.zeros(2*n),rhs]),options={'time_limit':left,'mip_rel_gap':0.})
  if opt.status==2:
   status='optimal';lb=best;break
  d=getattr(opt,'mip_dual_bound',None)
  if d is not None and np.isfinite(d):lb=max(lb,int(np.ceil(d-1e-6)))
  if opt.x is None:break
  r=opt.x[rid]>.5
  added=0
  for j,buck in enumerate(risk.buckets):
   val,alpha=buck.separation(r)
   if val>opt.x[bid[j]]+1e-8:added+=cut(j,alpha)
  valid=all(r[g].sum()==orig[g].sum() for g in deciles(c)) and abs(c)[~r].sum()>=abs(c)[~orig].sum()
  if valid:
   u,g=signed_eval(c,p,t,q,r)
   if u<5. and g<8.:
    pick=minimum(w[r],prob[r],np.zeros(r.sum()),1,min((5-u)/2,8-g))
    if pick is not None and len(pick)<best:
     best=len(pick);current=r
     mask=np.zeros(n,dtype=bool);mask[np.flatnonzero(r)[pick]]=True
     rhs[id_cap]=best-1
     if best==lb:status='optimal';break
     continue
  if not added:break
 u,g=signed_eval(c,p,t,q,current)
 inc=top(w[current&~mask],prob[current&~mask],1)
 assert lb<=best and u+2*inc<=5.+1e-8 and g+inc<=8.+1e-8
 np.savez(here/'joint'/f'{row.tag}.npz',r=current,h=mask)
 return dict(tag=row.tag,before=before,after=best,lower=lb,status=status,iterations=rep+1,seconds=monotonic()-start,net=u+2*inc,gross=g+inc,value=w[~current].sum(),count=current.sum())
if __name__=='__main__':
 from types import SimpleNamespace
 from concurrent.futures import ProcessPoolExecutor
 (here/'joint').mkdir(exist_ok=True)
 out=[]
 with ProcessPoolExecutor(2) as pool:
  for row in pool.map(fit,[SimpleNamespace(**v) for v in pd.read_csv('base.csv').query('kind=="signed"').to_dict('records')]):
   print(row,flush=True)
   out.append(row)
   pd.DataFrame(out).to_csv('joint.csv',index=False)
 with (here/'joint.sha256').open('x') as out:
  for f in sorted((here/'joint').glob('*.npz'))+[here/'joint.csv']:
   print(sha256(f.read_bytes()).hexdigest(),f.relative_to(here),sep='  ',file=out)
