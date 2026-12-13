from inputs import *
from guarded import Oracle
from protect import top

def evaluate():
 for line in (here/'freeze.sha256').read_text().splitlines():
  sha,f=line.split('  ')
  assert sha256((here/f).read_bytes()).hexdigest()==sha
 masks=np.load(here/'selections.npz')
 data=[]
 tab=pd.read_csv(here/'forecast.csv')
 for row in pd.read_csv(here/'base.csv').itertuples():
  if pd.isna(row.count):continue
  take,(c,p,t,q)=get(row.arm,row.site,row.month)
  assert sha256(b''.join(a.tobytes() for a in [c,p,t,q])).hexdigest()==row.inputs
  truth=np.load(source(row.site,row.arm)[1]/f'{row.site}-evaluation.npy')[take]
  r=np.load(here/'rosters'/f'{row.tag}.npy')
  assert sha256(r.tobytes()).hexdigest()==row.roster
  w=abs(c)*100./abs(c).sum()
  auto=Oracle(c,p,truth)
  base_net=auto.net_cut(r,0)[0]
  base_gross=auto.gross_cut(r,0)[0]
  for e in tab[(tab.tag==row.tag)&(tab.feasible)&(tab.epsilon==0)].itertuples():
   for rule in ['optimal','amount','probability','money','greedy','none','all']:
    a=masks[e.key+'-'+rule] if rule not in ('none','all') else np.zeros_like(r) if rule=='none' else r
    assert not (a&~r).any()
    oracle=Oracle(c,p,np.where(a,p,truth))
    net=oracle.net_cut(r,e.k)[0]
    gross=oracle.gross_cut(r,e.k)[0]
    data.append(dict(tag=row.tag,arm=row.arm,site=row.site,month=row.month,k=e.k,rule=rule,count=r.sum(),protected=a.sum(),auto_net=base_net,auto_gross=base_gross,net=net,gross=gross,passes=net<=row.cap+1e-8 and gross<=8+1e-8))
  print(row.tag,base_net,base_gross,flush=True)
  pd.DataFrame(data).to_csv('replay.csv',index=False)
if __name__=='__main__':evaluate()
