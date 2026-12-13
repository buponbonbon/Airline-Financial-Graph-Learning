"""Seal and evaluate the small October panel separately."""
import sys,hashlib
from run_finite_sign import here,BoundsModel,Risk,samples,np,pd
from guarded import Oracle
from datetime import datetime,timezone
folder=here/'tyreso'
def freeze():
 files=[folder/'tyreso-choices.npz',folder/'cohort.csv',here/'certificate.csv',here/'holdout-protocol.md']
 for site,m,k,l,(c,p,t,q) in samples():
  if site!='tyreso':continue
  tag=f'tyreso-10-{k}'
  model=BoundsModel(Risk(c,p,t,q,1.),k,True)
  lb,base,status=model.solve(12)
  assert status=='optimal' and lb==base.sum()==8
  np.save(here/'candidates'/f'{tag}-add.npy',base)
  files.append(here/'runs'/f'{tag}.csv')
  for suffix in [3,4,5,'add']:
   path=here/'candidates'/f'{tag}-{suffix}.npy'
   assert model.acceptable(np.load(path))
   files.append(path)
 with (folder/'october.sha256').open('x') as f:
  for path in files:print(hashlib.sha256(path.read_bytes()).hexdigest(),path.relative_to(here),sep='  ',file=f)
 (folder/'frozen.utc').write_text(datetime.now(timezone.utc).isoformat())
def evaluate():
 for item in (folder/'october.sha256').read_text().splitlines():
  sha,path=item.split('  ')
  assert hashlib.sha256((here/path).read_bytes()).hexdigest()==sha
 output=[]
 for site,m,k,l,(c,p,t,q) in samples():
  if site!='tyreso':continue
  truth=np.load(folder/'labels/tyreso-evaluation.npy')
  oracle=Oracle(c,p,truth)
  for suffix in [3,4,5,'add']:
   r=np.load(here/'candidates'/f'tyreso-10-{k}-{suffix}.npy')
   net,gross,value=BoundsModel(Risk(c,p,t,q,1.),k,True).evaluate(r)
   output.append(dict(k=k,n=len(c),rule=suffix,work=r.sum(),forecast_upper=net,forecast_gross=gross,value=value,
     wrong=(p!=truth).sum(),archived_net=oracle.net_cut(r,k)[0],archived_gross=oracle.gross_cut(r,k)[0]))
 pd.DataFrame(output).to_csv(folder/'october-replay.csv',index=False)
 print(pd.DataFrame(output).to_string(index=False))
if __name__=='__main__':{'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
