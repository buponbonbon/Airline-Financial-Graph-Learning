from controls import *
def main():
 data=[];masks={};bounds={}
 for f in ['audit1','refined','tightened','pressure','rank']:
  a=pd.read_csv(f+'.csv') if f=='audit1' else pd.read_csv(f+'.csv',names=['tag','lower','upper'])
  for r in a.itertuples():bounds[r.tag]=max(int(r.lower),bounds.get(r.tag,0))
 allcontrols=[]
 for r in sample().itertuples():
  d=pd.read_csv('checked/'+r.tag+'.csv').iloc[0].to_dict()
  d['lb']=max(bounds.get(r.tag,0),int(r.lower))
  assert d['lb']<=d['joint']<=d['split']<=d['old']
  assert abs(d['auto_lo']-d['auto_hi'])<1e-6
  assert d['joint']<=min(h.sum() for name,h in choices(r).items() if name!='lower'),r.tag
  assert d['net']<=5 and d['gross']<=8 and d['automatic']>=40-1e-7
  d['closed']=d['lb']==d['joint']
  data.append(d)
  c=pd.read_csv('controls/'+r.tag+'.csv');assert (c.n==d['joint']).all()
  allcontrols.append(c)
  for key,h in methods(r,read(r)).items():masks[r.tag+'__'+key]=h
 pd.DataFrame(data).to_csv('results.csv',index=False)
 pd.concat(allcontrols).to_csv('controls.csv',index=False)
 np.savez_compressed('frozen.npz',**masks)
 from datetime import datetime,timezone
 Path('frozen-utc.txt').write_text(str(datetime.now(timezone.utc))+'\n')
 Path('freeze.sha256').write_text(''.join(sha256(Path(p).read_bytes()).hexdigest()+'  '+p+'\n' for p in ['results.csv','controls.csv','sensitivity.csv','frozen.npz','frozen-utc.txt','design.md','core.py','master.py','project.py','controls.py','finalize.py','checkarchive.py']))
if __name__=='__main__':main()
