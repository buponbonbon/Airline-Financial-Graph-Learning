"""Reconcile every reported decision from aggregate results alone."""
from pathlib import Path
import pandas as pd
from collections import Counter
root=Path(__file__).resolve().parent
def read(name):
 return pd.read_csv(root/name)
def main():
 primary=read('threshold.csv').query('arm!="october"')
 assert len(primary)==444
 for row in primary.itertuples():
  assert (int(row.numerator)>5*int(row.denominator))==row.excluded
 assert primary.groupby('mode').excluded.sum().to_dict()=={'grid':146,'half':144,'single':78}
 prices=read('price.csv').groupby('site').bound.max()
 assert min(prices)>10
 other=read('secondary.csv')
 assert len(other)==34 and sum(other.bound>10)==29 and other.work.notna().sum()==3
 assert set(other[(other.bound<=10)&other.work.isna()].site)==set(prices.index)
 results=read('counterfactual.csv')
 signed=read('zero-archive.csv')
 missing=read('refine.csv')
 proof=read('signed-perfect.csv')
 assert signed.archived_pass.sum()==3 and (signed.archived_k1_net>5.).all()
 assert len(results)==74 and len(results.drop_duplicates(['site','month']))==56
 assert len(signed)==4 and (proof.gross_free_lb>2.5).all()
 assert not any(signed.net>5.) and not any(signed.gross>8.) and not any(signed.value<40.)
 records=[]
 for i in results.itertuples():
  key=(i.arm,i.site,i.month)
  status=None
  if i.pass_zero:
   assert int(i.net_numerator)<5*int(i.denominator) and i.value>=40.
   status='additive_witness'
  elif i.zero_lower>5.00001:status='modal_LP_excluded'
  elif key in set(zip(signed.arm,signed.site,signed.month)):status='signed_only_witness'
  elif key in set((r.arm,r.site,r.month) for r in missing.itertuples() if r.pair_lower>5.00001):status='two_vector_LP_excluded'
  assert status
  record=dict(arm=i.arm,site=i.site,month=i.month,n=i.n,k0=status)
  for k in [1,3]:
   row=primary[(primary.arm==i.arm)&(primary.site==i.site)&(primary.month==i.month)&(primary.cap==k)&(primary['mode']=='grid')].iloc[0]
   assert i.inputs==row.inputs and row.excluded==(i.site!='tyreso')
   record[f'k{k}_lower']=row.bound
   record[f'k{k}']='infeasible' if row.excluded else 'tie_1712'
  record['lost_at_one']=bool(status.endswith('witness') and record['k1']=='infeasible')
  records.append(record)
 tab=pd.DataFrame(records)
 assert tab.lost_at_one.sum()==39 and len(tab[tab.lost_at_one].drop_duplicates(['site','month']))==29
 print(tab.k0.value_counts().to_string())
 print('39 losses of feasibility in 29 site-months. 146 of 148 exclusions. All signed-only witnesses reconciled.')
 tab.to_csv(root/'decisions.csv',index=False)
if __name__=='__main__':main()
