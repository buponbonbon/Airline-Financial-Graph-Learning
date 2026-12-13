from examine import arrays,here,directory
from run_finite_sign import np,pd
from guarded import Oracle
from close_zero import signed_eval
from hashlib import sha256
from datetime import datetime,timezone
import sys
def paths():
 for path in sorted((here/'zero-candidates').glob('*.npy')):
  site,mo=path.stem.split('-')
  m=int(mo)
  arm='legacy' if site=='kirkkonummi' else 'original'
  cache=directory(site,arm)
  key=cache/f'{site}-choices.npz'
  labels=(cache if site=='mynamaki' else cache.parent/'labels' if site=='rusko' else cache.parent.parent/'labels')/f'{site}-evaluation.npy'
  yield path,site,m,arm,key,labels
def freeze():
 with (here/'signed-zero.sha256').open('x') as out:
  for path,s,m,arm,key,labels in paths():
   print(sha256(path.read_bytes()).hexdigest(),path.relative_to(here),sep='  ',file=out)
 (here/'signed-zero.utc').write_text(datetime.now(timezone.utc).isoformat())
def evaluate():
 seal=(here/'signed-zero.sha256').read_text().splitlines()
 data=[]
 for row,(path,s,m,arm,key,labels) in zip(seal,paths(),strict=True):
  assert row.split()[0]==sha256(path.read_bytes()).hexdigest()
  r=np.load(path)
  c,p,t,q=arrays(s,m,arm)
  with np.load(key) as f:take=f['month']==m
  oracle=Oracle(c,p,np.load(labels)[take])
  net,gross=signed_eval(c,p,t,q,r)
  w=100.*abs(c)/abs(c).sum()
  value=w[~r].sum()
  refnet=oracle.net_cut(r,0)[0]
  refgross=oracle.gross_cut(r,0)[0]
  data.append(dict(site=s,month=m,arm=arm,n=len(r),count=r.sum(),net=net,gross=gross,value=value,archived_net=refnet,archived_gross=refgross,archived_k1_net=oracle.net_cut(r,1)[0],archived_k1_gross=oracle.gross_cut(r,1)[0],archived_pass=refnet<=5 and refgross<=8 and value>=40))
 print(pd.DataFrame(data).to_string(index=False))
 pd.DataFrame(data).to_csv('zero-archive.csv',index=False)
if __name__=='__main__':{'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
