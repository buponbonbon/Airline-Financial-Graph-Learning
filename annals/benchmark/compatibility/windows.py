from auto import *
from protect import frontier
def main():
 rows=[]
 d=pd.read_csv('results.csv').set_index('tag')
 for r in sample().itertuples():
  a=d.loc[r.tag]
  if a.split<=a.joint:continue
  c,p,t,q,review=read(r);w=abs(c)*100./abs(c).sum();e=(q*(p[:,None]!=t)).sum(1)
  cap=int(a.joint)
  hmin=frontier(w[review],e[review],0.*e[review],1,cap)[-1]
  upper=a.auto_lo+2*hmin
  assert upper>5 and upper<=a.split_on_joint+1e-7
  wh=sum(abs(c))
  rows.append(dict(tag=r.tag,n=cap,net_ub=a.net,split_floor=upper,gap_pp=upper-a.net,down=5-a.net,up=upper-5,gross_lb_at_cap=w[~review]@e[~review]+hmin))
 df=pd.DataFrame(rows);df.to_csv('windows.csv',index=False);print(df.round(7).to_string(index=False))
if __name__=='__main__':main()
