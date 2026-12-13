"""Post hoc equal-count comparison. Use the same h as threshold optimization."""
from inputs import *
from guarded import Oracle
from protect import greedy
from hashlib import sha256
def run():
 for line in (here/'freeze.sha256').read_text().splitlines():
  sha,f=line.split('  ')
  assert sha256((here/f).read_bytes()).hexdigest()==sha
 masks=np.load(here/'selections.npz')
 data=[]
 tab=pd.read_csv(here/'forecast.csv')
 picks={}
 for row in pd.read_csv(here/'base.csv').itertuples():
  if pd.isna(row.count): continue
  take,(c,p,t,q)=get(row.arm,row.site,row.month)
  r=np.load(here/'rosters'/f'{row.tag}.npy')
  assert sha256(r.tobytes()).hexdigest()==row.roster
  w=abs(c[r])*100./abs(c).sum()
  x=(q[r]*(p[r,None]!=t[r])).sum(1)
  for e in tab[(tab.tag==row.tag)&(tab.feasible)&(tab.epsilon==0)].itertuples():
   h=int(e.optimal)
   for name,score in [('amount',w),('money',w*x),('probability',x),('greedy',None),('optimal',None)]:
    if name=='optimal':a=masks[e.key+'-optimal']
    else:
     ids=greedy(w,x,np.zeros_like(x),e.k,e.budget) if name=='greedy' else np.argsort(-score,kind='stable')
     a=np.zeros_like(r)
     a[np.flatnonzero(r)[ids[:h]]]=True
    assert a.sum()==h and not (a&~r).any()
    picks[row.tag,e.k,name]=a
 for row in pd.read_csv(here/'base.csv').itertuples():
  if pd.isna(row.count):continue
  take,(c,p,t,q)=get(row.arm,row.site,row.month)
  truth=np.load(source(row.site,row.arm)[1]/f'{row.site}-evaluation.npy')[take]
  r=np.load(here/'rosters'/f'{row.tag}.npy')
  for (tag,k,rule),a in picks.items():
   if tag!=row.tag:continue
   oracle=Oracle(c,p,np.where(a,p,truth))
   net=oracle.net_cut(r,k)[0]
   gross=oracle.gross_cut(r,k)[0]
   data.append(dict(tag=tag,arm=row.arm,k=k,rule=rule,protected=a.sum(),net=net,gross=gross,passes=net<=row.cap+1e-8 and gross<=8+1e-8))
  print(row.tag,flush=True)
  pd.DataFrame(data).to_csv(here/'matched.csv',index=False)
if __name__=='__main__':run()
