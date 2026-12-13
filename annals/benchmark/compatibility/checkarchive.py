from auto import *
from inputs import source,get
from guarded import Oracle
def main():
 for line in Path('freeze.sha256').read_text().splitlines():
  sha,f=line.split('  ');assert sha256(Path(f).read_bytes()).hexdigest()==sha
 masks=np.load('frozen.npz');data=[]
 for row in sample().itertuples():
  c,p,t,q,r=read(row)
  take,_=get(row.arm,row.site,row.month)
  truth=np.load(source(row.site,row.arm)[1]/f'{row.site}-evaluation.npy')[take]
  for method in ['joint','split','previous','amount','money','probability','greedy','none','all']:
   a=np.zeros_like(r)
   if method=='all':a=r.copy()
   elif method!='none':a[r]=masks[row.tag+'__'+method]
   oracle=Oracle(c,p,np.where(a,p,truth))
   n=oracle.net_cut(r,1)[0];g=oracle.gross_cut(r,1)[0]
   data.append(dict(tag=row.tag,method=method,count=int(a.sum()),net=n,gross=g,passes=n<=5+1e-8 and g<=8+1e-8))
 df=pd.DataFrame(data);df.to_csv('archive.csv',index=False)
 print(df[~df.tag.str.startswith('late')].groupby('method').passes.sum())
if __name__=='__main__':main()
