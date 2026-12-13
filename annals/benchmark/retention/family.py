"""Check the closed-form frontier against the general two-price recurrence."""
import numpy as np,pandas as pd
from frontier import frontier
def main():
 rows=[]
 for n,k in [(8,1),(16,2),(24,3)]:
  for eps in [0.,.01,.05,.2]:
   w=5/n;g=np.r_[np.full(n,2*w),np.full(8*n,w)]
   e=np.full(9*n,.4)
   for r in [1,n//2,n-1]:
    low=.01/n
    d=np.r_[np.full(r,.30),np.full(n-r,low),np.full(8*n,.2)]
    fp=frontier(g,e,d,k,eps)
    for h in range(n+1):
     for l in range(n+1):
      x=np.sort(d[:n]).copy();x[l:]=.4
      x[n-h:]=np.minimum(x[n-h:],.4*eps)
      V=w*(k+min(k,sum(x)))
      assert abs(V-fp[h,l])<1e-9
      passes=bool(fp[h,l]<=w*(k+.2)+1e-10)
      if n*eps<=.25:assert passes==(h>=r and h+l>=n)
      rows.append((n,k,eps,r,h,l,fp[h,l],V,passes))
 pd.DataFrame(rows,columns='n k eps r checks retained dp closed_form feasible'.split()).to_csv('family.csv',index=False)
 print(len(rows),'comparisons passed')
if __name__=='__main__':main()
