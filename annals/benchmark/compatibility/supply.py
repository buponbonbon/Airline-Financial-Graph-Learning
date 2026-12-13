"""Extract direction prices only, after the archive replay. The recorded choices are immutable."""
from controls import *
import json
a=pd.read_csv('results.csv').set_index('tag')
f=np.load('frozen.npz')
prices={}
for r in sample().itertuples():
 tag=r.tag
 if a.loc[tag,'split']==a.loc[tag,'joint']:continue
 h=f[tag+'__joint']
 P=Projection(read(r),'upper');m=P.m
 m.run(fixed=h,goal='net',ignore_gross=True,seconds=60.)
 z=m.last
 d=np.bincount(m.i,weights=m.q*np.maximum(0.,m.w[m.i]-z[m.rev]),minlength=len(h))
 h2=np.zeros_like(h)
 h2[np.argsort(-d,kind='stable')[:int(h.sum())]]=True
 print(tag,int((h!=h2).sum()),min(d[h])-max(d[~h]),P.audit(z,h2,0),flush=True)
 prices[tag]=z.tolist()
Path('prices.json').write_text(json.dumps(prices,indent=2)+'\n')
