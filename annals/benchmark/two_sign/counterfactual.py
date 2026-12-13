"""Exact checks of the upper witnesses. The modal relaxation supplies lower bounds."""
from perfect_check import *
from scipy.optimize import linprog
from run_finite_sign import BoundsModel,Risk
def main():
 table=pd.read_csv('switch-exact.csv',dtype={'net_numerator':str,'denominator':str})
 for key,(c,p,t,q) in task_list():
  arm,s,m,k=key
  if k!=1 or arm=='october':continue
  i,=table.index[(table.arm==arm)&(table.site==s)&(table.month==m)]
  if int(table.at[i,'status'])==1:
   _,r,_=BoundsModel(Risk(c,p,t,q,1.),0,True).solve(15.)
   if r is not None:
    num,den=check(c,p,t,q,r)
    assert num<5*den
    table.loc[i,['work','net_numerator','denominator','net_upper','value','roster','status','pass_zero','switch']]=[
      int(r.sum()),str(num),str(den),num/den,100*abs(c)[~r].sum()/abs(c).sum(),sha256(r.tobytes()).hexdigest(),3,True,table.at[i,'excluded']]
  w=100.*abs(c)/abs(c).sum()
  n=len(c)
  gross=w*(q*(p[:,None]!=t)).sum(axis=1)
  A,b=base(w)
  h=np.bincount(p).argmax()
  positive=(p==h)==(c>0)
  x=(q*((p[:,None]==h)!=(t==h))).sum(axis=1)
  a=np.arange(11)[:,None]/10
  y=2*w*np.minimum(x,2*np.where(positive[None,:],a,1-a)-x)
  R=np.vstack((np.c_[A,np.zeros(len(A))],np.r_[-gross,0],np.c_[-y,-np.ones(11)]))
  ub=np.r_[b,8.-gross.sum(),-y.sum(axis=1)]
  fit=linprog(np.r_[np.zeros(n),1.],A_ub=csr_matrix(R),b_ub=ub,bounds=[(0,1)]*n+[(0,None)],method='highs')
  if fit.success:table.loc[i,'zero_lower']=fit.fun
  elif fit.status==2:table.loc[i,'gross_impossible']=True
  else:raise ArithmeticError(fit.message)
  assert not (table.at[i,'pass_zero'] and (not fit.success or fit.fun>5.00001))
  table.to_csv('counterfactual.csv',index=False)
 print(table.groupby('arm')[['pass_zero','excluded','switch']].sum())
 print(table[['pass_zero','excluded','switch']].sum())
 print(table[table.switch].groupby('site').size())
 print('LP eliminated',sum(table.zero_lower.fillna(100.)>5.00001))
 print('remaining',table.query('not pass_zero and zero_lower<=5.00001')[['arm','site','month','zero_lower']])
if __name__=='__main__':main()
