from refine import *
def evaluate(r):
 dat=read(r)
 P=Projection(dat,'upper')
 m=P.m
 a=P.eval(np.zeros(len(m.z)))
 L=Projection(dat,'lower')
 b=L.cache[0][0]
 assert a>=b-1e-7
 def split(aut,guard,eps=0.):
  opt=minimum(m.w,m.e,eps*m.e,1,min(2.5-aut,8-m.gr0)-guard)
  return len(opt) if opt is not None else -1
 low=split(b,-1e-6)
 high=split(a,1e-7)
 assert low==high,(r.tag,low,high)
 best=None
 for name,h in sorted(choices(r).items(),key=lambda x:x[1].sum()):
  inf,_=m.run(fixed=h,goal='net',seconds=90.,guard=0.,ignore_gross=True)
  if inf.get('net',10)>5-1e-9 or inf.get('gross',10)>8-1e-9:continue
  net,gross=P.audit(m.last,h,0.)
  assert abs(net-inf['net'])<1e-6 and abs(gross-inf['gross'])<1e-7
  if net>5-1e-9 or gross>8-1e-9:continue
  best=h;break
 assert best is not None,r.tag
 H=top(m.w,m.e*~h,1)
 data=dict(tag=r.tag,kind=r.kind,old=int(r.optimal),old_lb=int(r.lower),auto_lo=2*b,auto_hi=2*a,split=low,joint=int(h.sum()),net=net,gross=gross,split_on_joint=2*(b+H),via=name,automatic=r.value)
 for eps in [.01,.05]:
  suffix=str(int(eps*100))
  res,_=m.run(fixed=h,eps=eps,goal='net',seconds=90.,guard=0.,ignore_gross=True)
  assert res['status']==0
  val,gr=P.audit(m.last,h,eps)
  assert abs(val-res['net'])<2e-6
  data.update({'fix_net'+suffix:val,'fix_gross'+suffix:gr,'fix_pass'+suffix:val<=5 and gr<=8,'split_feas'+suffix:split(a,1e-7,eps)})
 return data,{'joint':h,'split':choices(r)['split']}
def main():
 Path('checked').mkdir(exist_ok=True)
 for r in sample().itertuples():
  path=Path('checked/'+r.tag+'.csv')
  if path.exists() and pd.read_csv(path).joint.iloc[0]<=min(h.sum() for h in choices(r).values()):continue
  d,picks=evaluate(r);print(d['tag'],d['joint'],d['split'],d['via'],d['net'],flush=True)
  pd.DataFrame([d]).to_csv(path,index=False)
  np.savez(path.with_suffix('.npz'),**picks)
if __name__=='__main__':main()
