from master import *
from improve import *
import os
def setup(P):
 m=P.m
 for s in range(len(m.S)):
  cost=m.base[s]
  for ids,i,j,cover,w,beta in m.hall:
   u=np.zeros(len(w))
   np.maximum.at(u,i,cover[j,s]*1.-beta)
   cost-=w@u
  P.cache.append((cost,np.eye(len(m.S))[s]))
def lower_bound(row,upper,eps=0.,limit=20,extra=0,prev=None,guard=2e-6,verbose=False):
 begin=monotonic()
 model=Projection(read(row),'lower',extra)
 m=model.m
 setup(model)
 lo=prev if prev is not None else (int(row.lower) if eps==0 else 0)
 if lo>=upper:return lo,0,0,None
 a=m.w
 rank=np.argsort(-a)
 tight=upper>100 or row.kind=='signed'
 cutoffs=[len(a)] if tight else [min(len(a),upper+15),min(len(a),max(3*upper,100)),len(a)]
 last=None
 reps=0
 for size in sorted(set(cutoffs)):
  use=np.zeros(len(a),bool);use[rank[:size]]=True
  keep=use[m.i]
  if size<len(a):keep &= (m.q>1e-5)
  for tt in range(18):
   left=limit-(monotonic()-begin)
   if left<0 or lo>=upper:break
   reps+=1
   status,lb,h,z,A=solve(model,lo,upper-1,guard=-guard,eps=eps,seconds=left,seed=keep)
   if status==2:lo=upper;break
   if lb is not None and np.isfinite(lb):lo=max(lo,int(np.ceil(lb-1e-5)))
   if h is None:break
   own=model.eval(z)
   if verbose:print(row.tag,'try',size,tt,status,lo,sum(h),round(A,7),round(own,7),flush=True)
   if own<=A+5e-7:
    last=(h,z)
    break
 return lo,round(monotonic()-begin,2),reps,last
if __name__=='__main__':
 Path('lower').mkdir(exist_ok=True)
 data=[]
 for row in sample().itertuples():
  if row.lower>=row.optimal:continue
  tag=row.tag
  path='heur/'+tag+'.npz'
  h=np.load(path)['h']
  upper=min(int(h.sum()),dict(zip(['original-rusko-2','original-rusko-7'],[170,50])).get(tag,99999))
  lo,sec,rep,last=lower_bound(row,upper,limit=18,verbose=True)
  if last is not None:np.savez('lower/'+tag+'.npz',h=last[0],z=last[1])
  result=dict(tag=tag,upper=upper,lower=lo,sec=sec,rounds=rep)
  data.append(result);print(result,flush=True)
  pd.DataFrame(data).to_csv('audit1.csv',index=False)
