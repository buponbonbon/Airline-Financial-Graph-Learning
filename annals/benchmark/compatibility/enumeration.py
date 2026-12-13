"""Independent certificate for k=1 and epsilon >= 0 on arbitrary small budgets."""
from validation import *
def main():
 rng=np.random.default_rng(441053)
 checks=0;rows=0;maxgap=0
 for rep in range(80):
  n=5;b=3
  c=rng.integers(1,71,n)*rng.choice([1,-1],n)
  q=rng.multinomial(20,[.35,.35,.3],n)/20
  p=rng.integers(0,b,n);t=np.tile(np.arange(b),(n,1))
  r=np.arange(n)<3;eps=[0.,.01,.05,.5][rep%4];dat=c,p,t,q,r
  m=Model(dat,'upper',9); values=[];g=100*abs(c)/sum(abs(c))
  for h0 in product([0,1],repeat=3):
   h=np.array(h0,bool)
   value=2*literal(*dat,h,1,eps)
   fit,_=m.run(fixed=h,goal='net',eps=eps,ignore_gross=True)
   maxgap=max(maxgap,abs(fit['net']-value))
   values.append((value,sum(h)));rows+=1
  points=sorted(set(round(v[0],6) for v in values))
  for cap in [points[0]-.01,points[-1]+.01]+[(a+b)/2 for a,b in zip(points,points[1:]) if b-a>.001]:
   expected=min([k for val,k in values if val<=cap]+[4])
   fit,_=m.run(eps=eps,cap=cap,ignore_gross=True,guard=0.)
   got=fit.get('count',4)
   assert got==expected and fit['status'] in (0,2),(fit,expected)
   checks+=1
 assert maxgap<1e-6
 print(rows,'fixed masks solved by explicit LP and projected LP,',checks,'net-only count problems matched exhaustive enumeration. Max error',maxgap)
if __name__=='__main__':main()
