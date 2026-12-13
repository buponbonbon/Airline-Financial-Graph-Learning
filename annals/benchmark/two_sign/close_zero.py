from perfect_check import *
from examine import arrays
from run_finite_sign import Risk
from quantile_review import solve,deciles
from scipy.optimize import linprog
from pathlib import Path
def signed_eval(c,p,t,q,r):
 check(c,p,t,q,r)
 # Independent calculation by integrating the aligned quantile step functions.
 total=int(abs(c).sum())
 buckets={}
 gross=0
 for i in np.where(~r)[0]:
  ai=int(c[i])
  fr=[float(z).as_integer_ratio() for z in q[i]]
  unit=max(d for _,d in fr)
  raw=[a*(unit//d) for a,d in fr]
  vals={}
  for amount,month in zip(raw,t[i]):
   if month!=p[i]:vals[month]=vals.get(month,0)+amount
  den=sum(raw)
  gross+=abs(ai)*((sum(vals.values())*D+den-1)//den)
  for bucket,mass in list(vals.items())+[(p[i],sum(vals.values()))]:
   w=ai if bucket==p[i] else -ai
   prob,rem=divmod(D*mass,den)
   buckets.setdefault(bucket,[]).append((w,prob,int(rem!=0)))
 net=0
 for items in buckets.values():
  v=sum(w for w,pr,z in items if w<0)
  prev=0
  jumps=sorted([(pr if w<0 else D-pr,abs(w)) for w,pr,z in items])
  for pos,size in jumps:
   net+=(pos-prev)*abs(v)
   v+=size
   prev=pos
  net+=(D-prev)*abs(v)+sum(abs(w)*err for w,pr,err in items)
 return 100*net/(D*total),100*gross/(D*total)
def main():
 tab=pd.read_csv('counterfactual.csv').query('not pass_zero and zero_lower<=5.00001')
 (here/'zero-candidates').mkdir(exist_ok=True)
 rows=[]
 for row in tab.itertuples():
  arm,s,m=row.arm,row.site,row.month
  c,p,t,q=arrays(s,m,arm)
  w=100*abs(c)/abs(c).sum()
  prob=np.sum(q*(p[:,None]!=t),axis=1)
  idx=np.argsort(prob)
  lower=np.minimum(w[idx],np.maximum(0.,40.-np.r_[0.,w[idx].cumsum()[:-1]]))@prob[idx]
  n=len(c)
  A,b=base(w)
  lp=linprog(-w*prob,A_ub=csr_matrix(A),b_ub=b,bounds=(0,1),method='highs')
  assert lp.success
  rec=dict(arm=arm,site=s,month=m,n=n,gross_free_lb=lower,gross_lp_lb=w@prob+lp.fun)
  risk=Risk(c,p,t,q,1.)
  # A feasibility objective for the same quantile cut model, then minimum workload.
  import quantile_review as qr
  standard=qr.milp
  def feasible(obj,*args,**kwargs):return standard(np.zeros(len(obj)),*args,**kwargs)
  for option in ('minimum','feasible'):
   qr.milp=standard if option=='minimum' else feasible
   res=solve(risk,deciles(c),(5.,8.,40.),(n-round(.8*n),n-round(.2*n)),seconds=5. if option=='minimum' else 10.)
   qr.milp=standard
   rec[option]=res.status if option=='minimum' else 'witness' if res.review is not None else 'none'
   if res.review is not None:
    r=res.review
    net,gross=signed_eval(c,p,t,q,r)
    assert net<5 and gross<8 and np.allclose([net,gross],risk.metrics(r)[:2],atol=1e-6)
    rec.update(net=net,gross=gross,value=w[~r].sum(),work=int(r.sum()),sha=sha256(r.tobytes()).hexdigest())
    np.save(here/'zero-candidates'/f'{s}-{m}.npy',r)
    break
  rows.append(rec)
  print(rec,flush=True)
  pd.DataFrame(rows).to_csv('signed-perfect.csv',index=False)
if __name__=='__main__':main()
