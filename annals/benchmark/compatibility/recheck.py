from tighten import *
# Net-only necessary test. A solution with <=K protections can be made into a top-K solution at its prices.
def compute(r,K):
 tag=r.tag
 P=Projection(read(r),'lower');setup(P)
 m=P.m;C=2.500002
 h=np.load("frozen.npz")[tag+"__joint"]
 if P.force(C).sum()>K:return True
 m.run(fixed=h,goal='net',ignore_gross=True,seconds=35.)
 for z in [m.last,.95*m.last,1.05*m.last,P.make_bounds(C)]:P.eval(z)
 if P.force(C).sum()>K:return True
 for j in range(len(m.z)):
  if P.force(C).sum()>K:return True
  z=P.make_bounds(C);z[np.arange(len(z))!=j]=0.
  P.eval(z)
 U=P.make_bounds(C)
 L=np.zeros_like(U)
 B=P.force(C)
 # lower limits on each price using just its class and known cap on D(z).
 a=max(v for v,_ in P.cache)
 w=m.w;lo=int(sum(B));n=len(w)
 print('start',tag,K,a,lo,flush=True)
 def score(z):return np.bincount(m.i,weights=m.q*np.maximum(0.,w[m.i]-z[m.rev]),minlength=n)
 for trial in range(3):
  for j in range(len(U)):
   ids=m.rev==j;rate=np.bincount(m.i[ids],weights=m.q[ids],minlength=n)
   p0,p1=0.,U[j]
   for _ in range(22):
    d=(p0+p1)/2
    # Full nonnegative residual from all classes using upper bounds on all other prices.
    z=U.copy();z[j]=d
    b=score(z)[~B]
    if a+np.sort(b)[:n-K].sum()>C+2e-7:p0=d
    else:p1=d
   L[j]=max(L[j],p0-1e-8)
  if np.any(L>U+1e-7):return True
  P.eval(L)
  U=P.make_bounds(C)
  high=score(L);low=score(U)
  qth=np.sort(high)[-K]
  B|=low>qth+1e-8
  if sum(B)>K:return True
  if sum(B)<K:free=(~B)&(high>=np.sort(low[~B])[-(K-sum(B))]-1e-8)
  else:free=np.zeros(n,bool)
  print('rank',tag,B.sum(),free.sum(),L.round(3),U.round(3),flush=True)
 # Pairwise sufficient domination. Extremum over L,U box at endpoints or weight breakpoints.
 Q=np.zeros((n,len(U)));np.add.at(Q,(m.i,m.rev),m.q)
 idx=np.flatnonzero(free)
 rank=np.zeros(n,int);pairs=[]
 for i in idx:
  # Find cases dominating i.
  d=np.full(len(idx),0.)
  for j in range(len(U)):
   weights=w[idx];coeff=Q[idx,j]
   def dif(x):return coeff*np.maximum(weights-x,0)-Q[i,j]*np.maximum(w[i]-x,0)
   d+=np.minimum.reduce([dif(v) for v in [L[j],U[j],np.clip(weights,L[j],U[j]),np.clip(w[i],L[j],U[j])]])
  dom=idx[d>1e-8]
  if len(dom)>=K-sum(B):free[i]=False
  else:pairs.extend((k,i) for k in dom)
 print('prune',tag,free.sum(),len(pairs),flush=True)
 for trial in range(6):
  status,dual,pick,z,A=ranksolve(P,K,K,guard=-2e-6,seconds=20,minimum=True,mark=B,free=free,L=L,pairs=pairs)
  print('test',tag,trial,status,dual,A,flush=True)
  if status==2 or (dual is not None and dual>C+1e-6):return True
  if pick is None:break
  v,g=P.audit(z,pick,0.)
  print('point',v,g,flush=True)
  if v<5.000005:
   up=Model(read(r),'upper')
   fit,_=up.run(fixed=pick,goal='net',ignore_gross=True)
   print('upper',fit,flush=True)
   if fit.get('net',10)<5-1e-8 and fit['gross']<8-1e-8:raise AssertionError(tag)
   break
  P.eval((z+m.last)*.5)
 return False
if __name__=='__main__':
 from ranked import ranksolve
 records=[]
 table=pd.read_csv('results.csv').set_index('tag')
 for r in sample().itertuples():
  target=int(table.loc[r.tag,'joint'])
  if r.lower==target:flag='inherited'
  else:
   flag='reconfirmed' if compute(r,target-1) else 'unresolved'
  print('audit',r.tag,flag,flush=True)
  records.append(dict(tag=r.tag,target=target,result=flag))
  pd.DataFrame(records).to_csv('recheck.csv',index=False)
