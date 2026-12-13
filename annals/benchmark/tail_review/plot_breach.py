"""Plot a fixed roster's lower and upper bounds on its breach probability."""

import argparse
import calendar
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(source,output):
    rows=pd.read_csv(source).sort_values(['site','month','ranking','review_share'])
    sites={'akaa':'Akaa','kuopio':'Kuopio','mynamaki':'Mynämäki','tyreso':'Tyresö'}
    abbreviations={'confidence':'Conf.','monetary':'Amount'}
    labels=[f'{sites[r.site]}  {calendar.month_abbr[r.month]}  ·  '
            f'{abbreviations[r.ranking]} {r.review_share:.0%}' for r in rows.itertuples()]
    y=np.arange(len(rows),dtype=float)
    y[1:]+=np.cumsum(rows.site.to_numpy()[1:]!=rows.site.to_numpy()[:-1])*.38
    old=100*np.minimum(rows.markov,rows.failed_count)
    low=100*rows.chance_lower
    high=100*rows.chance_upper
    navy='#203743'
    amber='#9c421e'
    teal='#13776d'
    background='#eaf5f1'
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':11.5,'pdf.fonttype':42,
                         'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy}):
        fig,ax=plt.subplots(figsize=(7.55,4.4))
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#8295a0')
        ax.axvspan(0,10,facecolor=background,zorder=0)
        ax.axvline(10,ls=(0,(3,2)),color=teal,lw=1.2,zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e1e7ea',lw=.65)
        ax.hlines(y,high,old,color='#687e8a',linestyle=(0,(1.0,2.2)),lw=1.1,zorder=2)
        ax.scatter(old,y,facecolors='white',edgecolors='#687e8a',s=24,zorder=3)
        ax.hlines(y,low,high,color=amber,lw=2.6,zorder=4)
        ax.scatter(low,y,color=amber,marker='|',s=52,lw=1.3,zorder=5)
        ax.scatter(high,y,color=amber,marker='|',s=52,lw=1.3,zorder=5)
        exact=rows.chance_status.eq('rational')
        ax.scatter(low[exact],y[exact],color=teal,marker='D',s=30,zorder=6)
        ax.set_yticks(y,labels)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.tick_params(axis='x',length=3)
        ax.set_ylim(y[-1]+.75,-.75)
        ax.set_xlim(0,103)
        ax.set_xticks([0,10,25,50,75,100])
        ax.set_xlabel('Worst probability of exceeding 5% net discrepancy (%)',labelpad=7)
        legend=[Line2D([],[],lw=2.6,color=amber,label='Breach probability interval'),
                Line2D([],[],marker='o',mfc='white',mec='#687e8a',ls='',label='Simple upper bound'),
                Line2D([],[],marker='D',color=teal,ls='',label='Exact at 10% cap')]
        ax.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,1.025),
                  ncol=3,frameon=False,columnspacing=1.0,handletextpad=.5,fontsize=9.4)
        fig.tight_layout(pad=.75)
        fig.savefig(output,bbox_inches='tight',pad_inches=.025)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table',type=Path)
    parser.add_argument('pdf',type=Path)
    args=parser.parse_args()
    plot(args.table,args.pdf)
