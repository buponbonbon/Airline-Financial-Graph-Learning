"""Check the delivered tables, counts, bounds and search metadata offline."""
import numpy as np,pandas as pd,json
from pathlib import Path
f=pd.read_csv('frontier.csv');a=pd.read_csv('family.csv');g=pd.read_csv('general.csv')
assert len(f)==492 and f.instance.nunique()==24 and np.max(abs(f.dp-f.full_law))<1e-9
assert len(a)==11940 and max(abs(a.dp-a.closed_form))<1e-9
r=a[a.n*a.eps<=.25]
assert (r.feasible==((r.checks>=r.r)&(r.checks+r.retained>=r.n))).all()
assert len(g)==192 and max(abs(g.lower-g.joint_law))<1e-7 and max(abs(g.upper-g.joint_law))<1e-7
t=pd.read_csv('retention.csv');c=pd.read_csv('../compatibility/results.csv')
v=t.merge(c,on='tag',validate='one_to_one');assert len(t)==len(v)==39
assert (v.checks==v.joint).all() and np.allclose(v.separate_net,v.split_on_joint+v.auto_hi-v.auto_lo)
assert (v.gross<8).all() and (v.automatic>=40).all() and (v.verified_upper<5).all()
assert (v.rows==0).sum()==36 and (v.separate_net<5).sum()==30
assert v.rows.sum()==33 and v.m.sum()==32627
prices=json.load(open('prices7.json'))
for row in t.itertuples():
 if row.rows:
  assert row.pool_lower>5 and row.verified_upper<=5
  assert ('budget '+str(row.rows-1)+' it 0 2 None None') in Path(row.tag+'.log').read_text()
 if row.tag in prices:
  ids=prices[row.tag]['indices'];assert len(set(ids))==row.rows and all(0<=i<row.m for i in ids)
for path,n in [('prefix.csv',[182,159,107,169,34,48]),('unprotected.csv',[5,7,23,83,7,22])]:
 x=pd.read_csv(path).merge(t,on='tag')
 assert list(x.prefix)==n and (x.minimum==x.rows).all() and (x.prefix>=x.minimum).all()
 assert (x.one_fewer_lower>5).all() and (x.certified_upper<5).all()
z=pd.read_csv('literature/queries.csv');hits=pd.read_csv('literature/hits.csv')
assert z.hits.sum()==3317 and len(hits)==2535 and hits.has_abstract.sum()==880
print('PASS. Generated examples, 39 fixed lists, three exclusion logs, twelve prefix controls and retrieval counts.')
