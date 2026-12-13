"""Two balanced, common-input families. All amounts, q(error), memberships and budgets agree."""
from core import *
from protect import minimum,top
def family(n,aligned,eps):
 # Interleave review and automatic members so every stable decile is balanced.
 m=20*n;r=np.arange(2*m)%2==0
 c=np.ones(2*m)
 p=np.zeros(2*m,int);t=np.tile([0,1],(2*m,1))
 q=np.zeros_like(t,dtype=float);q[:,0]=1.;q[r]=[0,1]
 q[1:2*n-1:2]=[0,1];q[2*n-1]=[.5,.5]
 if not aligned:
  p[2::2]=1;q[2::2]=[1,0]
 M=Model((c,p,t,q,r),'upper');w=2.5/n
 fit,h=M.run(eps=eps,guard=0.,seconds=20.)
 out=-1 if fit['status']==2 else fit['count']
 idx=minimum(M.w,M.e,M.e*eps,1,w/2)
 split=-1 if idx is None else len(idx)
 assert split==(m if m*eps<=.5 else -1)
 expected=split if aligned else 1
 assert out==expected and fit['status'] in (0,2)
 if out!=-1:assert fit['net']<=5+1e-6 and fit['gross']<=8
 return (n,m,aligned,eps,split,out)
if __name__=='__main__':
 a=[family(n,b,e) for n in [2,3,5,10,25,50] for e in [0.,.01,.05] for b in [True,False]]
 pd.DataFrame(a,columns=['n','m','all_aligned','eps','split','joint']).to_csv('separation.csv',index=False)
 print(len(a),'direct optimizations of the paired examples checked. Infeasible coded -1.')
