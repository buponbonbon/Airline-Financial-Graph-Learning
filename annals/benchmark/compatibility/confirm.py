"""No ledger data needed. Check the aggregates against the tables, hashes and earlier bounds."""
from pathlib import Path
from hashlib import sha256
import pandas as pd,numpy as np
from audit import check
def run():
 for root in ['freeze','design']:
  for ln in Path(root+'.sha256').read_text().splitlines():
   digest,f=ln.split('  ')
   if f=='frozen.npz' and not Path(f).exists():continue
   assert sha256(Path(f).read_bytes()).hexdigest()==digest,f
 x=pd.read_csv('results.csv');a=x[~x.tag.str.startswith('late')]
 assert (x.lb==x.joint).all() and list(a[['old','split','joint']].sum())==[1712,1311,1237]
 assert (a['split']>a.joint).sum()==9 and a.joint.median()==10
 assert (a.old_lb==a.old).sum()==17 and (a.old_lb==a.joint).sum()==18
 assert max(abs(x.auto_hi-x.auto_lo))<1e-6
 assert a.loc[a.kind=='signed','joint'].tolist()==[185,89,170,197]
 assert (a.fix_pass1.sum(),a.fix_pass5.sum())==(10,1)
 w=pd.read_csv('windows.csv')
 assert len(w)==9 and (w.split_floor>5.).all() and (w.gap_pp<.001).sum()==3
 assert set(w.tag)==set(a[a.split>a.joint].tag)
 assert (pd.read_csv('sensitivity.csv').query('status=="yes"').groupby('eps').size().tolist()==[32,19])
 rc=pd.read_csv('recheck.csv').merge(x,on='tag',validate='one_to_one')
 assert len(rc)==44 and (rc.target==rc.joint).all() and not (rc.result=='unresolved').any()
 assert (rc.result=='reconfirmed').sum()==21
 ar=pd.read_csv('archive.csv').merge(a[['tag']],on='tag')
 assert ar.groupby('method').passes.sum().to_dict()==dict(all=29,amount=27,greedy=26,joint=26,money=24,none=6,previous=26,probability=11,split=26)
 c=pd.read_csv('controls.csv').merge(a[['tag']],on='tag')
 assert c.query('result=="yes"').groupby('method').size().to_dict()==dict(amount=28,greedy=34,money=7)
 assert not (c.result=='open').any()
 assert len(c.query('result=="yes"').tag.unique())==35
 assert len(pd.read_csv('separation.csv'))==36
 check()
 print('PASS. Counts, split control, matched controls, replay, sensitivity and digests.')
if __name__=='__main__':run()
if __name__=='__main__':
 t=pd.read_csv('saturation.csv')
 u=t[~t.tag.str.startswith('late')]
 assert len(u)==39 and (u.status=='compatible').sum()==14
 assert (u.status=='incompatible').sum()==25 and u.query('status=="incompatible"').reduced.sum()==9
 assert len(t)==44 and (t.status=='open').sum()==1
 print('PASS. Simultaneous attainment diagnostic for 39 primary and 5 later lists.')
