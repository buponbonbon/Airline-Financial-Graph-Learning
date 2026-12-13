from pathlib import Path
import pandas as pd,numpy as np
def check():
 x=pd.read_csv('results.csv')
 data=x[~x.tag.str.startswith('late')].copy()
 later=x[x.tag.str.startswith('late')]
 assert len(data)==39 and len(later)==5 and x.tag.nunique()==44
 assert ((x.lb<=x.joint)&(x.joint<=x.split)&(x.split<=x.old)&(x.net<=5)&(x.gross<=8)&(x.automatic>=40-1e-8)).all()
 assert (abs(x.auto_lo-x.auto_hi)<1e-6).all()
 assert (x.loc[x.joint<x.split,'split_on_joint']>5).all()
 print('matched counts',data.closed.sum(),'with later',later.closed.sum(),'improved',sum(data.split>data.joint),'prior improved',sum(data.old>data.joint))
 print('max gap',max(data.joint-data.lb))
 print('new sensitivity fixed',data.fix_pass1.sum(),data.fix_pass5.sum())
 print(data[['old','split','joint','lb']].agg(['sum','median']))
 print(data[(data.split>data.joint)|(~data.closed)][['tag','old','split','joint','lb','net','split_on_joint']].to_string(index=False))
 print('closed signed',data.query('kind=="signed"').closed.sum())
 c=pd.read_csv('controls.csv')
 z=c[c.tag.isin(data.tag)]
 assert len(z)==156 and (z.merge(data,on='tag').n==z.merge(data,on='tag').joint).all()
 print(z.groupby(['method','result']).size())
 print('best per roster',z.query('result=="yes"').tag.nunique())
 print('later',c[~c.tag.isin(data.tag)].groupby(['method','result']).size())
 s=pd.read_csv('sensitivity.csv')
 assert len(s)==78
 print(s.groupby(['eps','status']).size())
 if Path('archive.csv').exists():
  a=pd.read_csv('archive.csv')
  assert len(a)==396
  assert (a[a.method.isin(['joint','amount','money','greedy','probability'])].merge(x,on='tag').eval('count==joint',engine='python')).all()
  print(a[a.tag.isin(data.tag)].groupby('method').passes.sum())
  print(a[a.tag.isin(later.tag)].groupby('method').passes.sum())
if __name__=='__main__':check()
