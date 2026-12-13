"""Check the non-nesting and arbitrarily poor ranking examples."""
from protect import compare,top
import numpy as np
from itertools import combinations
w=np.array([2.,3.,4.])
p=np.array([1.,.6,.4])
for h,best in [(1,(2,)),(2,(0,1))]:
 scores=sorted((round(top(w,p*np.isin(np.arange(3),a,invert=True),1),8),a) for a in combinations(range(3),h))
 assert scores[0][1]==best and scores[0][0]<scores[1][0]
 print(h,scores)
for L in (2,10,50,100,250,500,1000):
 w=np.repeat([2.,1.,.5],[L,11,L])
 p=np.repeat([.1/L,.1,.5],[L,11,L])
 res=compare(w,p,1,0.,.67)
 assert len(res['optimal'])<=11
 assert all(len(a)>=L for key,a in res.items() if key!='optimal')
 print(L,{key:len(a) for key,a in res.items()})
