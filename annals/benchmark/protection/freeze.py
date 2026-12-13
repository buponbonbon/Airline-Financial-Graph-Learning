from inputs import *
from protect import compare,top
from time import monotonic
from datetime import datetime,timezone

def freeze():
 out=[]
 masks={}
 for row in pd.read_csv(here/'base.csv').itertuples():
  if pd.isna(row.count):continue
  _,(c,p,t,q)=get(row.arm,row.site,row.month)
  tag=row.tag
  assert sha256(b''.join(a.tobytes() for a in [c,p,t,q])).hexdigest()==row.inputs
  r=np.load(here/'rosters'/f'{tag}.npy')
  assert sha256(r.tobytes()).hexdigest()==row.roster
  w=100.*abs(c[r])/abs(c).sum()
  x=(q[r]*(p[r,None]!=t[r])).sum(axis=1)
  budget=min((row.cap-row.net)/2.,8.-row.gross)
  for k in (1,3):
   for eps in (0.,.01,.05):
    start=monotonic()
    res=compare(w,x,k,eps,budget)
    key=f'{tag}-{k}-{int(100*eps)}'
    detail=dict(tag=tag,key=key,arm=row.arm,site=row.site,month=row.month,n=row.n,count=int(r.sum()),k=k,epsilon=eps,budget=budget,feasible=bool(res),seconds=monotonic()-start)
    for name,ids in res.items():
     detail[name]=len(ids)
     sel=np.zeros_like(r)
     sel[np.flatnonzero(r)[ids]]=True
     masks[key+'-'+name]=sel
     if name=='optimal':
      v=x.copy()
      v[ids]*=eps
      inc=top(w,v,k)
      detail.update(net=row.net+2*inc,gross=row.gross+inc)
    if res:
     detail['best_static']=min(detail[j] for j in ('amount','probability','money'))
     detail['best_control']=min(detail['best_static'],detail['greedy'])
    out.append(detail)
  print(tag,row.count,out[-6].get('optimal'),out[-6].get('best_static'),out[-6].get('greedy'),flush=True)
  pd.DataFrame(out).to_csv(here/'forecast.csv',index=False)
 np.savez_compressed(here/'selections.npz',**masks)
 with (here/'freeze.sha256').open('x') as file:
  for f in ('design.md','base.csv','forecast.csv','selections.npz'):
   print(sha256((here/f).read_bytes()).hexdigest(),f,sep='  ',file=file)
 (here/'freeze-utc.txt').write_text(datetime.now(timezone.utc).isoformat())
if __name__=='__main__':freeze()
