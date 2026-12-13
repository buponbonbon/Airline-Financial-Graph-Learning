"""Reconstruct every withheld choice from original forecasts, the count table and nine price vectors."""
from controls import *
import json
from hashlib import sha256
def recover():
 prices=json.loads(Path('prices.json').read_text())
 table=pd.read_csv('results.csv').set_index('tag')
 target=next(line.split()[0] for line in Path('freeze.sha256').read_text().splitlines() if line.endswith('frozen.npz'))
 masks={}
 Path('checked').mkdir(exist_ok=True)
 for r in sample().itertuples():
  tag=r.tag;row=table.loc[tag];data=read(r)
  P=Projection(data,'upper');m=P.m
  P.autocost=P.eval(np.zeros(len(m.z)))
  h0=initial(P)
  assert h0.sum()==row.split
  if tag in prices:
   z=np.array(prices[tag])
   d=np.bincount(m.i,weights=m.q*np.maximum(0.,m.w[m.i]-z[m.rev]),minlength=len(m.h))
   h=np.zeros_like(h0);h[np.argsort(-d,kind='stable')[:int(row.joint)]]=True
   val,gr=P.audit(z,h,0.)
  else:
   h=h0
   fit,_=m.run(fixed=h,goal='net',ignore_gross=True,seconds=80.)
   val,gr=P.audit(m.last,h,0.)
  assert abs(val-row.net)<1e-6 and abs(gr-row.gross)<1e-6 and val<5 and gr<8
  np.savez('checked/'+tag+'.npz',joint=h,split=h0)
  for key,v in methods(r,data).items():
   assert v is not None
   masks[tag+'__'+key]=v
 np.savez_compressed('recovered.npz',**masks)
 digest=sha256(Path('recovered.npz').read_bytes()).hexdigest()
 print('Reconstructed',len(masks),'arrays. Digest',digest)
 if digest!=target:raise ValueError('Reconstruction differs. Check original roster, package versions and protection inputs.')
 if Path('frozen.npz').exists():assert sha256(Path('frozen.npz').read_bytes()).hexdigest()==target
 else:Path('recovered.npz').rename('frozen.npz')
if __name__=='__main__':recover()
