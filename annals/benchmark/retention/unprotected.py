"""Equal-policy controls. Reveal reviewed forecasts by amount or by expected gross exposure."""
from evidence import *
def compare(path,folder):
 path=Path(path);folder=Path(folder)
 data=pd.read_csv(folder/'retention.csv').set_index('tag');out=[]
 for row in sample().itertuples():
  if row.tag not in data.index or data.loc[row.tag,'rows']==0:continue
  h=np.load(path/'checked'/(row.tag+'.npz'))['joint'].astype(bool)
  case=read(row)
  U=Test(case,'upper',h);L=Test(case,'lower',h)
  for name,key in [('unprotected_amount',np.where(h,-1.,U.w)),('unprotected_exposure',np.where(h,-1.,U.w*U.e))]:
   order=np.argsort(-key,kind='stable')
   cache={}
   def test(n):
    if n not in cache:
     mask=np.zeros(len(h),bool);mask[order[:n]]=True
     lo,hi,_,_=U.lp(mask)
     if hi>5-1.e-7:lo,_,_,_=L.lp(mask)
     else:lo=np.nan
     assert hi<5-1.e-7 or lo>5+1.e-7,(n,lo,hi)
     cache[n]=(hi<5-1.e-7,lo,hi)
    return cache[n]
   low,high=0,len(h)
   while low+1<high:
    m=(low+high)//2
    if test(m)[0]:high=m
    else:low=m
   assert test(high)[0] and not test(low)[0]
   line=dict(tag=row.tag,ranking=name,minimum=int(data.loc[row.tag,'rows']),prefix=high,one_fewer_lower=test(low)[1],certified_upper=test(high)[2])
   out.append(line);print(line,flush=True)
   pd.DataFrame(out).to_csv(folder/'unprotected.csv',index=False)
if __name__=='__main__':compare(*sys.argv[1:])
