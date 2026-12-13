"""Draw the two article results figures from Proposition 6 and archived outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
folder=Path(__file__).resolve().parent
root=folder.parents[1]
teal,amber,navy,gray='#00695f','#a55310','#142f40','#bcc9cb'
mpl.rcParams.update({'pdf.fonttype':42, 'font.size':10, 'axes.labelcolor':navy,
'text.color':navy,'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':gray,
'axes.spines.right':False,'axes.spines.top':False,'xtick.major.size':0,'ytick.major.size':0})
def save(fig,name):
    fig.savefig(root/name,metadata={'CreationDate':None},bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(6.2,2.55))
ax.set_xlim(-.6,40.6)
ax.set_ylim(4.81,5.115)
ax.set(xticks=[0,5,10,15,20,25,30,35,40],yticks=[4.85,4.90,4.95,5,5.05,5.10],
    ylabel='Worst expected net loss (%)', xlabel='Number of perfect second checks')
ax.axhline(5,color=navy,lw=1,dashes=(4,3))
ax.text(39.8,5.008,'5% limit',ha='right',va='bottom',color=navy)
df=pd.read_csv(folder/'matched_information.csv').query('m==40 and error_probability==0.1 and eps==0')
for name,col,marker in [('uniform',amber,'s'),('concentrated',teal,'o')]:
    m,e,w=40,.1,1.25
    d=[e/m]*m if name=='uniform' else [.8*e]+[.2*e/39]*39
    loss=5+2*w*(e-np.r_[0,np.cumsum(d)]-2*e/3)
    h=int(np.flatnonzero(loss<=5)[0])
    assert h==df.loc[df.profile==name,'solver'].item()
    ax.plot(range(41),loss,marker=marker,ms=2.7,lw=1.6,color=col)
    ax.scatter(h,loss[h],s=59,marker=marker,facecolor=col,edgecolor='white',linewidth=1,zorder=4)
    ax.annotate(str(h)+' checks' if h>1 else '1 check',(h,loss[h]),xytext=(h+2,loss[h]+(.066 if h>1 else .06)),
            color=col,weight='bold',arrowprops=dict(arrowstyle='-',color=col,lw=1,shrinkB=5))
ax.text(24.6,4.952,'Uniform',color=amber,ha='left')
ax.text(11,4.84,'Concentrated',color=teal,ha='center')
save(fig,'figure2.pdf')
def read(name):
    a=pd.read_csv(folder/(name+'.csv'))
    return a[~a.tag.str.startswith('late')].copy()
a,c,r=map(read,['results','controls','archive'])
assert len(a)==39 and (a.lb==a.joint).all()
matched=c.merge(a[['tag','joint']],on='tag')
assert (matched.n==matched.joint).all() and not (c.result=='open').any()
methods=['joint','greedy','amount','money','probability']
labels=['Joint evaluation','Marginal gain','Amount','Expected loss','Error probability']
r=r[r.method.isin(methods)].merge(a[['tag','joint']],on='tag')
assert (r['count']==r.joint).all()
forecast=[int(((a.net<=5+1e-7)&(a.gross<=8+1e-7)&(a.automatic>=40-1e-7)).sum())]+[sum((c.method==k)&(c.result=='yes')) for k in methods[1:]]
replay=[sum((r.method==k)&r.passes) for k in methods]
assert forecast==[39,34,28,7,0] and replay==[26,26,27,24,11]
fig,ax=plt.subplots(figsize=(5.3,2.55))
ax.set(yticks=range(5),yticklabels=labels,xticks=[0,10,20,30,39],xlim=(-.5,43),ylim=(4.50,-.54),xlabel='Configurations meeting all limits (out of 39)')
ax.grid(axis='x',color='#dbe2e3',linewidth=.65)
ax.set_axisbelow(True)
ax.spines['left'].set_visible(False)
for values,off,col,lab in [(forecast,-.18,teal,'Forecast'),(replay,.18,amber,'Recorded months')]:
    y=np.arange(5)+off
    ax.barh(y,values,.245,color=col,label=lab)
    for v,t in zip(values,y):
        ax.text(v+.6,t,str(v),ha='left',va='center',fontsize=9.5,color=col,weight='bold')
ax.legend(loc='lower center',bbox_to_anchor=(.48,1.005),frameon=False,ncol=2,borderaxespad=0,handlelength=1.4)
save(fig,'figure3.pdf')
