"""Independent fixed-budget calculation for the fractional follower in Weninger (2026), Sec. 2.
Run in this directory with path argument pointing to the reconstructed protection directory
containing paths.json, base.csv, rosters and forecast.csv as in benchmark/protection.
No labels, no calls to the authors' optimization code. Tolerances are percentage points.
"""
import numpy as np, pandas as pd,sys,json
from pathlib import Path
from hashlib import sha256
def directory(root,row):
 a,s=row.arm,row.site
 config=json.loads((root/'paths.json').read_text())
 if a=='quarter': return root/config['quarter2' if s.endswith('q3') else 'quarter']
 if a=='late': return root/config['late']
 if a!='original':return root/config['later']/a
 return root/config[dict(akaa='municipal',mynamaki='municipal',sipoo='transfer',valkeakoski='transfer').get(s,s)]
def run(root):
 f=pd.read_csv(root/'forecast.csv')
 out=[]
 for a in pd.read_csv(root/'base.csv').itertuples():
  with np.load(directory(root,a)/(a.site+'-choices.npz')) as raw:
   c,p,t,q=[raw[x][raw['month']==a.month] for x in ('cents','proposal','targets','posterior')]
  r=np.load(root/'rosters'/(a.tag+'.npy'))
  assert sha256(b''.join(x.tobytes() for x in (c,p,t,q))).hexdigest()==a.inputs
  assert sha256(r.tobytes()).hexdigest()==a.roster
  w=(q[r]*(t[r]!=p[r,None])).sum(1)
  v=100*abs(c[r])/abs(c).sum()
  profits=v*w
  rows=f[f.tag==a.tag]
  targets=set([0,len(w)])
  for h in rows.optimal.dropna().astype(int):targets.update([h,max(h-1,0)])
  # Weninger: fixed h, separate removable (1-eps) and locked eps slices.
  # Both have profit/weight v, so order by the full gain before scaling.
  z=np.unique(np.r_[0,v])
  best={row.key:np.full(2,np.inf) for row in rows.itertuples()}
  for start in range(0,len(z),128):
   price=z[start:start+128]
   full=np.maximum(profits[None,:]-price[:,None]*w[None,:],0.)
   left=np.c_[np.zeros(len(price)),np.cumsum(np.sort(full,axis=1),axis=1)]
   for row in rows.itertuples():
    h=int(row.optimal) if row.feasible else len(w)
    ix=[len(w)-h,len(w)-max(h-1,0)]
    cost=price[:,None]*row.k + row.epsilon*left[:,[-1]]+(1-row.epsilon)*left[:,ix]
    best[row.key]=np.minimum(best[row.key],cost.min(axis=0))
  for row in rows.itertuples():
   now,prev=best[row.key]
   if row.feasible:
    h=int(row.optimal)
    matched=(now<=row.budget+1e-10 and (not h or prev>row.budget+1e-10))
   else:
    h=len(w);matched=now>row.budget+1e-10
   out.append([row.key,row.arm,row.k,row.epsilon,row.feasible,h,row.budget,now,prev if h else np.nan,matched])
  print(a.tag,flush=True)
 result=pd.DataFrame(out,columns='key arm k epsilon feasible tested_h limit value_h value_h_minus_1 consistent'.split())
 result.to_csv('mapping.csv',index=False)
 print(result.groupby(['k','epsilon']).agg({'feasible':'sum','consistent':'sum'}))
 print(result[~result.consistent].to_string())
if __name__=='__main__':run(Path(sys.argv[1]))
