from evidence import *
from scipy.optimize import Bounds,milp,LinearConstraint
from time import monotonic
def separate(T,cap,budget,seconds=30):
 # every feasible certificate with <=budget rows must pass each relaxation
 m=T.m;w=T.w;n=len(w);e=T.e;ix=T.ids
 res=[]
 for it in range(60):
  a=Model.__new__(Model)
  a.lo=[];a.hi=[];a.binary=[];a.I=[];a.J=[];a.V=[];a.rhs=[]
  z=a.var(len(m.z),0.,max(w));b=a.var(len(m.z),0.,1.)
  lev=a.var(len(m.S));D=a.var(1,lb=-100.)
  for v,y in T.pr.cache:a.con([(lev,y),(D,-1.)],-v)
  k,l=np.where(m.masks);a.con([(z[k],1.),(lev[l],-1.)],np.zeros(len(k)))
  X=a.var(n,0.,1.,1);V=a.var(n,0.,2.);B=a.var(n,0.,1.)
  share=m.q/e[m.i]
  start=len(a.rhs);a.con([(B,-1.)],np.zeros(n))
  a.I.append(start+m.i);a.J.append(b[m.rev]);a.V.append(share)
  a.con([(B,1.),(X,-1.),(V,-1.)],np.zeros(n))
  # minimum normalized charge F_i if hidden
  i,j=np.where((ix>=0)&T.live[:,None]);rev=ix[i,j]
  a.con([(B[i],1.),(V[i],-1.),(z[rev],-1/w[i]),(b[rev],-1.),(X[i],-2.)],-np.ones(len(i)))
  # known charge K_i is always a lower bound
  good=T.live[m.i];l=m.i[good]
  K=a.var(sum(good),0.,1.)
  a.con([(K,-1.),(z[m.rev[good]],-1/w[l])],-np.ones(len(l)))
  start=len(a.rhs);a.con([(V,-1.)],np.zeros(n))
  a.I.append(start+l);a.J.append(K);a.V.append(share[good])
  a.con([(X,1.)],budget)
  a.con([(D,1000.),(V,w*e*1000.)],cap*1000.)
  obj=np.zeros(len(a.lo));obj[X]=1.
  A=coo_matrix((np.concatenate(a.V),(np.concatenate(a.I),np.concatenate(a.J))),shape=(len(a.rhs),len(a.lo))).tocsc()
  ans=milp(obj,integrality=a.binary,bounds=Bounds(a.lo,a.hi),constraints=LinearConstraint(A,-np.inf,a.rhs),options={'time_limit':seconds,'mip_rel_gap':0.})
  print('budget',budget,'it',it,ans.status,ans.fun,getattr(ans,'mip_dual_bound',None),flush=True)
  if ans.status==2:return budget+1,None
  if ans.x is None:return None,None
  zz=np.maximum(0.,ans.x[z]);bb=np.clip(ans.x[b],0.,1.)
  out=T.keep(zz,bb)
  if out is not None:
   keep,val=out
   if sum(keep)<=budget:return int(np.ceil(ans.mip_dual_bound-1e-5)),(keep,val,zz,bb)
  if ans.status==1 or T.pr.cache[-1][0]+T.pr.cache[-1][1]@(m.masks*zz[:,None]).max(axis=0)<=ans.x[D][0]+1e-7:
   return int(np.ceil(ans.mip_dual_bound-1e-5)),None
 return None,None
def trial(key,path,out):
 row=sample().set_index('tag',drop=False).loc[key];data=read(row)
 h=np.load(Path(path)/'checked'/(key+'.npz'))['joint'].astype(bool)
 t=Test(data,'lower',h)
 t.lp(np.ones(len(h),bool));t.lp(np.zeros(len(h),bool))
 for j in range(len(t.m.S)):
  p=np.eye(len(t.m.S))[j];m=t.m;v=p@m.base
  for ids,i,k,cover,w,c in m.hall:
   d=np.zeros(len(w));np.maximum.at(d,i,(cover@p)[k]-c);v-=d@w
  t.pr.cache.append((v,p))
 B=int(pd.read_csv(Path(out)/'retention.csv').set_index('tag').loc[key,'rows'])
 print(key,'begin',B,flush=True)
 for step in range(10):
  lb,c=separate(t,2.500001,B-1,seconds=35)
  print(key,'LB',lb,flush=True)
  if c is None:break
  k,u,z,b=c;print(key,'try',sum(k),u,flush=True)
  U=Test(data,'upper',h)
  _,v,zz,bb=U.lp(k)
  if v>=5-2e-7:break
  B=int(sum(k))
  print(key,'upper',B,v,flush=True)
  json.dump(dict(indices=np.where(k)[0].tolist(),z=zz.tolist(),b=bb.tolist(),net=v),open(Path(out)/(key+'.json'),'w'))
  if lb==B:break
if __name__=='__main__':trial(*sys.argv[1:])
