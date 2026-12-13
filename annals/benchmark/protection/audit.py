"""Check released aggregate files and the statements in the paper."""
import pandas as pd,numpy as np
from pathlib import Path
from hashlib import sha256
root=Path(__file__).resolve().parent
def load(name):return pd.read_csv(root/(name+'.csv'))
def check():
 for name in ['design','joint-design','list-design','freeze','joint']:
  for line in (root/(name+'.sha256')).read_text().splitlines():
   digest,f=line.split('  ')
   if f.endswith('.npz'):continue
   assert sha256((root/f).read_bytes()).hexdigest()==digest
 a=load('base')
 assert len(a)==50 and a.tag.nunique()==50 and (a.value>=40.-1e-8).all()
 main=a[~a.arm.isin(['quarter','late'])]
 assert len(main)==39 and len(main.drop_duplicates(['site','month']))==29
 d=load('forecast').merge(load('bounds'),on='key',validate='one_to_one').merge(a[['tag','cap']],on='tag',validate='many_to_one')
 assert len(d)==300 and d.key.nunique()==300
 ok=d[d.feasible]
 assert (ok.net<=ok.cap+1e-8).all() and (ok.gross<=8+1e-8).all()
 assert all((ok.optimal<=ok[t]).all() for t in ('amount','probability','money','greedy','best_static','best_control'))
 assert (ok.lower<=ok.optimal).all() and ((ok.lower==ok.optimal)==(ok.status=='exact')).all()
 assert (d.loc[d.status=='excluded','lower']>d.loc[d.status=='excluded','count']).all()
 f=d[d.tag.isin(main.tag)]
 tol=load('tolerance')
 assert len(tol)==400
 tol=tol[tol.tag.isin(main.tag)]
 for k,e,c,m,x,o,b5,b10 in [(1,0,39,17,0,0,30,33),(1,.01,31,14,7,1,29,30),(1,.05,19,8,20,0,13,19),(3,0,39,6,0,0,15,27),(3,.01,31,8,7,1,13,23),(3,.05,17,4,22,0,7,9)]:
  z=f[(f.k==k)&(f.epsilon==e)]
  assert len(z)==39 and [z.feasible.sum(),sum(z.status=='exact'),sum(z.status=='excluded'),sum(z.status=='unresolved')]==[c,m,x,o]
  for l,q in [(.05,b5),(.10,b10),(1.,c)]:
   t=tol[(tol.fraction==l)&(tol.k==k)].merge(z,on='tag')
   assert len(t)==39 and (t.allowance>=e).sum()==q and ((t.allowance>=e)==(t.optimal<=t.h)).all()
 assert round(100*tol.query('fraction==1 and k==1').allowance.median(),2)==4.75
 z=f.query('k==1 and epsilon==0')
 assert (z.optimal.median(),z.optimal.sum(),z.amount.sum(),z.greedy.sum())==(10,1712,1824,1751)
 assert [sum(z.optimal<z[t]) for t in ['amount','money','best_static','greedy','best_control']]==[10,31,9,2,2]
 assert list((100*z.optimal/z['count']).agg(['min','median','max']).round(2))==[.21,2.36,95.52]
 assert f.query('k==3 and epsilon==0').optimal.median()==29
 j=load('joint')
 assert j.before.tolist()==[192,144,171,199] and (j.before==j.after).all() and (j.status=='bounded').all()
 assert j.merge(z,on='tag').eval('after==optimal').all()
 ml=load('matched');r=load('replay')
 assert len(ml)==500 and len(r)==700
 for x in [ml,r]:
  assert ((x.net<=np.where(x.arm=='quarter',10,5)+1e-8)&(x.gross<=(8+1e-8))==x.passes).all()
 assert ml.groupby(['tag','k']).protected.nunique().max()==1
 same=ml.query('rule=="optimal"').merge(r.query('rule=="optimal"'),on=['tag','k'])
 for field in ['net','gross','protected']:assert np.allclose(same[field+'_x'],same[field+'_y'])
 primary=ml[(ml.k==1)&ml.tag.isin(main.tag)].pivot(index='tag',columns='rule',values='passes')
 assert primary.sum().to_dict()==dict(amount=27,greedy=26,money=24,optimal=26,probability=12)
 assert list(primary[primary.amount!=primary.optimal].index)==['original-mynamaki-5']
 for arm,k,got,none in [('main',1,26,6),('main',3,28,2),('late',1,4,0),('quarter',1,5,3)]:
  sub=r[(r.k==k)&(r.tag.isin(main.tag) if arm=='main' else r.arm==arm)]
  totals=sub.groupby('rule').passes.sum()
  assert totals.optimal==got and totals['none']==none
  if arm=='main':assert totals['all']==29
 q=load('queue')
 assert q.groupby('rule').n.sum().eq(32627).all()
 assert q.groupby('rule').ratio.max().round(2).to_dict()==dict(amount=2.,doubling=1.4,greedy=1.22,money=3.33,probability=1870.)
 print('PASS: 50 rosters, 300 scenarios, 700 original and 500 matched evaluations, 400 tolerances, 32,627 queue targets. Table S8 and main results agree.')
if __name__=='__main__':check()
