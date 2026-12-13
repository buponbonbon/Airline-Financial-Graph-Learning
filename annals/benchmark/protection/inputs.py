from pathlib import Path
import sys,json,hashlib
import pandas as pd,numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp,linprog
from scipy.sparse import csr_matrix
here=Path(__file__).resolve().parent
bench=here/'manuscript/benchmark' if (here/'manuscript').exists() else here.parent
sys.path.insert(0,str(bench/'two_sign'))
from paired import base
from close_zero import signed_eval
from run_finite_sign import Risk,BoundsModel
from hashlib import sha256

def source(site,arm):
 d=json.loads((here/'paths.json').read_text())
 if arm in ['quarter','late']:
  path=here/d[('quarter2' if site.endswith('q3') else 'quarter') if arm=='quarter' else 'late']
  return path,path
 if arm!='original':return here/d['later']/arm,here/d['later_labels']
 group={'akaa':'municipal','mynamaki':'municipal','sipoo':'transfer','valkeakoski':'transfer'}.get(site,site)
 path=here/d[group]
 return path,(here/d['rusko_labels'] if site=='rusko' else path)
def tasks():
 d=pd.read_csv(bench/'two_sign/decisions.csv')
 for row in d[d.lost_at_one].itertuples():
  yield row.arm,row.site,row.month,row.k0=='signed_only_witness'
 for m in range(7,12):yield 'late','kuopio',m,False
 for name in ['akaa-q1','mynamaki-q1','kuopio-q1','kuopio-q2','kuopio-q3','tyreso-q3']:
  yield 'quarter',name,1,False
def get(a,s,m):
 folder,_=source(s,a)
 with np.load(folder/f'{s}-choices.npz') as f:
  keep=f['month']==m
  return keep,[f[key][keep] for key in ('cents','proposal','targets','posterior')]
def model(key):
 arm,s,m,signed=key
 _,(c,p,t,q)=get(arm,s,m)
 tag=f'{arm}-{s}-{m}'
 n=len(c)
 assert n>0 and np.allclose(q.sum(1),1.)
 g=100*abs(c)/abs(c).sum()
 prob=(q*(t!=p[:,None])).sum(1)
 gross=g*prob
 cap=10. if arm=='quarter' else 5.
 A,b=base(g)
 details=dict(tag=tag,arm=arm,site=s,month=m,n=n,cap=cap,inputs=sha256(b''.join(x.tobytes() for x in [c,p,t,q])).hexdigest())
 if signed:
  r=np.load(here/json.loads((here/'paths.json').read_text())['signed']/f'{s}-{m}.npy')
  assert sha256((here/json.loads((here/'paths.json').read_text())['signed']/f'{s}-{m}.npy').read_bytes()).hexdigest() in (bench/'two_sign/signed-zero.sha256').read_text()
  kind='signed'
 else:
  opt=milp(-gross,integrality=np.ones(n),bounds=Bounds(0.,1.),constraints=LinearConstraint(csr_matrix(A),-np.inf,b),options={'time_limit':2.,'mip_rel_gap':.0001})
  r=opt.x>.5 if opt.x is not None else None
  kind='gross'
  if r is None or 2*gross[~r].sum()>cap-1e-6:
   f=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0.,1.),constraints=LinearConstraint(csr_matrix(np.vstack([A,-gross])),-np.inf,np.r_[b,cap/2-1e-5-gross.sum()]),options={'time_limit':6.})
   r=f.x>.5 if f.x is not None else None
   kind='feasibility'
   if r is None and f.status!=2:
    _,r,_=BoundsModel(Risk(c,p,t,q,1.),0,True,thresholds=(cap,8.,40.)).solve(12.)
    kind='fallback'
   if r is None:return dict(**details,kind='no_additive' if f.status==2 else 'unresolved')
 assert (A@r-b).max()<1e-7
 assert all(abs(n*r[ix].sum()-len(ix)*r.sum())<=n for ix in np.array_split(np.argsort(abs(c),kind='stable'),10))
 assert 5*abs(c)[~r].sum()>=2*abs(c).sum()
 if signed:net,gr=signed_eval(c,p,t,q,r)
 else:gr=gross[~r].sum()+1e-9;net=2*gr
 assert net<cap and gr<8.
 np.save(here/'rosters'/f'{tag}.npy',r)
 return dict(**details,kind=kind,count=int(r.sum()),value=g[~r].sum(),net=net,gross=gr,roster=sha256(r.tobytes()).hexdigest())
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 (here/'rosters').mkdir(exist_ok=True)
 results=[]
 with ProcessPoolExecutor(2) as ex:
  for row in ex.map(model,tasks()):
   print(row['tag'],row['kind'],row.get('net'),flush=True)
   results.append(row)
   pd.DataFrame(results).to_csv(here/'base.csv',index=False)
