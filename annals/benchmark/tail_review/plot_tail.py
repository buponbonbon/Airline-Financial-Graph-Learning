"""Draw paired conditional risk certificates at print size."""

import argparse
import calendar
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def plot(source,output):
    data=pd.read_csv(source)
    eligible=data[(data.auto_value>=40)&(data.net_expected_bound<=5)&(data.gross_expected<=8)].copy()
    eligible=eligible.sort_values(['site','month','ranking','review_share'],kind='stable')
    labels={'akaa':'Akaa','kuopio':'Kuopio','mynamaki':'Mynämäki','tyreso':'Tyresö'}
    left=[]
    y=[]
    previous=None
    pos=0.
    for r in eligible.itertuples():
        if previous and previous!=r.site:
            pos+=.30
        month=calendar.month_abbr[r.month]
        left.append(f'{labels[r.site]}, {month}  {r.ranking} {r.review_share:.0%}')
        y.append(pos)
        pos+=1.
        previous=r.site
    with plt.rc_context({
        'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.labelcolor':'#26394c','xtick.color':'#26394c','ytick.color':'#26394c',
    }):
        fig,ax=plt.subplots(figsize=(7.15,4.05))
        ax.axvline(5.,ls=(0,(3,2)),lw=1.1,color='#344d5c',zorder=1)
        ax.hlines(y,eligible.net_expected_bound,eligible['tail'],color='#b7c4cf',lw=1.3,zorder=2)
        ax.scatter(eligible.net_expected_bound,y,facecolors='white',edgecolors='#117166',
                   marker='o',s=24,linewidth=1.2,zorder=3)
        ax.scatter(eligible['tail'],y,c='#994822',marker='D',s=23,edgecolors='#78381b',
                   linewidth=.40,zorder=3)
        ax.set_xlabel('Net monetary discrepancy (% of absolute voucher value)')
        ax.set_yticks(y,left)
        ax.tick_params(axis='y',length=0,pad=7)
        ax.invert_yaxis()
        ax.set_ylim(y[-1]+.6,-.65)
        ax.set_xticks(np.arange(0,21,5))
        ax.set_xlim(-.3,20.4)
        ax.grid(axis='x',alpha=.24,zorder=0)
        ax.legend(handles=[
            Line2D([],[],marker='o',ls='',mfc='white',mec='#117166',label='Expected-risk upper bound'),
            Line2D([],[],marker='D',ls='',mfc='#994822',mec='#78381b',label='Worst 10% tail'),
            Line2D([],[],ls=(0,(3,2)),color='#344d5c',label='5% net tolerance'),
        ], loc='lower right',frameon=True)
        fig.tight_layout(pad=.8)
        fig.savefig(output,bbox_inches='tight',pad_inches=.025)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table',type=Path)
    parser.add_argument('pdf',type=Path)
    args=parser.parse_args()
    plot(args.table,args.pdf)
