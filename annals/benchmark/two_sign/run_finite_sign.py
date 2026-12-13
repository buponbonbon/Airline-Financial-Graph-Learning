from examine import samples,here
import sys, os, hashlib, numpy as np, pandas as pd
from finite_sign import solve,projection
from concurrent.futures import ProcessPoolExecutor
bench=here/'manuscript/benchmark' if (here/'manuscript').exists() else here.parent
sys.path.insert(0,str(bench/'tail_review'))
from forecast_guard import Risk,BoundsModel
def job(payload):
 site,m,k,l,(c,p,t,q)=payload
 tag=f'{site}-{m}-{k}'
 n=len(c)
 span=(max(l,n-round(.8*n)),n-round(.2*n))
 assert np.allclose(q.sum(axis=1),1.) and (q>=0.).all()
 add,roster,status=BoundsModel(Risk(c,p,t,q,1.),k,True).solve(12)
 base=dict(site=site,month=m,cap=k,n=n,lower_known=span[0],add_status=status,add_lb=add,add_count=None if roster is None else int(roster.sum()),inputs=hashlib.sha256(b''.join(a.tobytes() for a in [c,p,t,q])).hexdigest())
 res=[]
 for b in (3,4,5):
  z,tail,a=projection(c,p,t,q,b)
  for mode in ('lower','upper'):
   r=solve(c,p,z,q,t,tail,k,mode,seconds=5.,span=span,presolve=not (site=='valkeakoski' and m==4 and b==5))
   item=dict(**base,b=b,mode=mode,signs=r.signs,rows=r.rows,status=r.status,lower=r.lower,seconds=r.seconds,proj_error=200*abs(c)@tail/abs(c).sum(),count=None if r.roster is None else int(r.roster.sum()),net=r.net,gross=r.gross,value=r.value)
   res.append(item)
   if mode=='upper' and r.roster is not None:
    np.save(here/'candidates'/f'{tag}-{b}.npy',r.roster)
   print(tag,status,b,mode,r.status,r.lower,item['count'],r.net,flush=True)
   pd.DataFrame(res).to_csv(here/'runs'/f'{tag}.csv',index=False)
   if mode=='lower' and r.status=='infeasible':break
 return res
if __name__=='__main__':
 for d in ('candidates','runs'):(here/d).mkdir(exist_ok=True)
 with ProcessPoolExecutor(2) as pool:
  rows=sum(pool.map(job,samples()),[])
 pd.DataFrame(rows).to_csv(here/'projection.csv',index=False)
