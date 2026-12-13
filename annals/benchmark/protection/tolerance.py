"""Largest conditional survival allowance for a fixed number of protected reviews."""
from inputs import *
from protect import top
def tolerance(w,p,k,D,h):
 best=-1.
 for z in np.unique(np.r_[0.,w[w<=D/k]]):
  val=np.maximum(w-z,0.)*p
  denom=val.sum() if h==len(p) else np.partition(val,len(p)-h)[-h:].sum() if h else 0.
  rem=D-k*z-(val.sum()-denom)
  if rem>=-1e-12:
   best=max(best,min(1.,max(0.,rem)/denom) if denom>0 else 1.)
 return best
if __name__=='__main__':
 out=[]
 for row in pd.read_csv(here/'base.csv').itertuples():
  _,(c,p,t,q)=get(row.arm,row.site,row.month)
  r=np.load(here/'rosters'/f'{row.tag}.npy')
  w=abs(c[r])*100./abs(c).sum()
  x=(q[r]*(p[r,None]!=t[r])).sum(1)
  D=min((row.cap-row.net)/2,8-row.gross)
  for k in [1,3]:
   for f in [0.05,0.10,0.25,1.]:
    h=int(np.floor(f*len(w)))
    eps=tolerance(w,x,k,D,h)
    if f==1.:
     assert eps>=0 and top(w,eps*x,k)<=D+1e-9
     if eps<1.-1e-6:assert top(w,(eps+1e-6)*x,k)>D
    out.append(dict(tag=row.tag,arm=row.arm,k=k,fraction=f,h=h,allowance=eps))
 df=pd.DataFrame(out)
 df.to_csv('tolerance.csv',index=False)
 print(df[~df.arm.isin(['late','quarter'])].groupby(['k','fraction']).allowance.agg(['min','median','max',lambda a:sum(a>=0),lambda a:sum(a>=.01),lambda a:sum(a>=.05)]).to_string())
 print(df[df.tag.isin(pd.read_csv('joint.csv').tag)&(df.fraction==1)&(df.k==1)].to_string())
