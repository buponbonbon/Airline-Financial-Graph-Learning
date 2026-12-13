"""Compare the two internal tests without reading any raw invoice or selecting new caps.
Run with the path to the original benchmark/two_sign folder as argument.
"""
from pathlib import Path
from fractions import Fraction
import sys,pandas as pd
def compare(folder):
 keys=['arm','site','month','cap','mode','period','inputs','denominator']
 def read(name):
  f=pd.read_csv(folder/(name+'.csv'),dtype={'numerator':str,'denominator':str})
  assert len(f.query('arm!="october"'))==444
  return f.query('arm!="october"')
 data=read('modal').merge(read('threshold'),on=keys,validate='one_to_one',suffixes=('_simple','_optimized'))
 assert len(data)==444
 rows=[]
 for t in data.itertuples():
  simple=Fraction(int(t.numerator_simple),int(t.denominator))
  bound=Fraction(int(t.numerator_optimized),int(t.denominator))
  rows.append([t.arm,t.site,t.month,t.cap,t.mode,float(simple),float(bound),float(bound-simple),simple>5,bound>5,simple>10,bound>10])
 a=pd.DataFrame(rows,columns='arm site month k mode simple optimized gain simple_5 optimized_5 simple_10 optimized_10'.split())
 a.to_csv('sign_comparison.csv',index=False)
 print(a.groupby('mode').gain.agg(['min','median','max',lambda x:sum(x>0)]))
 print(a.groupby('mode')[['simple_5','optimized_5','simple_10','optimized_10']].sum())
 print('5% disagreement',sum(a.simple_5!=a.optimized_5))
 b=a.query('mode=="grid"')
 print('148 restricted sign comparisons:',b.groupby('k').gain.agg(['min','median','max',lambda x:sum(x>0)]))
 print(b[b.simple_10!=b.optimized_10].to_string())
 q=pd.read_csv(folder/'secondary.csv').rename(columns={'cap':'k'})
 z=q.merge(b.query('arm=="original"'),on=['site','month','k'],validate='one_to_one')
 assert len(z)==34
 print('Secondary (without price)',z.simple_10.sum(),z.optimized_10.sum())
if __name__=='__main__':compare(Path(sys.argv[1]))
