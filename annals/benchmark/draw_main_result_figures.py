"""Generate the Fig. S7 and Fig. S5 vector artwork from the archived replay results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
INK = "#1E292D"
TEAL = "#145E57"
BLUE = "#29485F"
GRAY = "#6B777B"
LIGHT = "#DCE3E5"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavuserif",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.linewidth": .65,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.7,
    "font.size": 8.5,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def format_count(number, _):
    return f"{number:,.0f}"


def axes_style(ax, direction):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=2.7,width=.65,pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis=direction,color=LIGHT,linewidth=.60)


def save(fig, file):
    fig.savefig(BASE.parent / file,facecolor="white")
    plt.close(fig)


def plot_akaa():
    points = pd.read_csv(RESULTS/"main_akaa_figure_points.csv")
    fig = plt.figure(figsize=(4.70,4.35))
    fig.text(.074,.958,"a   Reviews by budget spacing",fontweight="bold",fontsize=10.4)
    fig.text(.074,.474,"b   Modeled handling-time break-even",fontweight="bold",fontsize=10.4)

    workload = fig.add_axes((.16,.61,.56,.272))
    values = fig.add_axes((.755,.61,.21,.272),sharey=workload)
    axes_style(workload,"x")
    workload.spines["left"].set_visible(False)
    workload.tick_params(axis="y",length=0)
    workload.set_xlim(3920,5320)
    workload.set_ylim(-.49,2.75)
    workload.set_yticks([2,1,0],[f"{x:g} pp" for x in points.budget_spacing_pp])
    workload.set_xticks([4000,4500,5000])
    workload.xaxis.set_major_formatter(FuncFormatter(format_count))
    workload.set_xlabel("Reviews required")
    values.set(xlim=(0,1))
    values.set_axis_off()

    values.text(.5,2.53,"Fewer reviews",ha="center",va="center",fontweight="bold")
    handles = [
        plt.Line2D([],[],linestyle="none",marker="o",mfc="white",mec=BLUE,label="Control"),
        plt.Line2D([],[],linestyle="none",marker="s",mfc=TEAL,mec=TEAL,label="Candidate"),
    ]
    workload.legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.015),
                    ncols=2,frameon=False,handletextpad=.25,columnspacing=.7)
    for y,row in zip([2,1,0],points.itertuples(index=False),strict=True):
        c,a=row.control_reviews,row.candidate_reviews
        workload.plot([a,c],[y,y],color="#9BA7AB",lw=1.2,zorder=2)
        workload.plot(c,y,marker="o",mec=BLUE,mfc="white",mew=1.25,ms=5.0,zorder=3)
        workload.plot(a,y,marker="s",mec=TEAL,mfc=TEAL,mew=.7,ms=4.4,zorder=3)
        reduction=(c-a)/c
        label = f"{reduction:.1%}" if y==2 else f"{reduction:.2%}"
        values.text(.5,y,label,ha="center",va="center",fontsize=9.0,fontweight="bold")

    duration = fig.add_axes((.16,.145,.80,.288))
    axes_style(duration,"y")
    fine = points.iloc[-1]
    u,w=int(fine.candidate_only),int(fine.control_only)
    qstar=w/u
    duration.set_xlim(.78,1.565)
    duration.set_ylim(-228,190)
    duration.set_xticks([.8,1.,qstar,1.4,1.55],["0.80","1.00","1.218","1.40","1.55"])
    duration.set_yticks([-200,-100,0,100])
    duration.set_xlabel(r"Mean duration ratio, candidate-only / control-only")
    duration.set_ylabel(r"Time difference $\Delta T/\bar{t}_B$")
    duration.axhline(0,color=GRAY,lw=.8)
    duration.axvline(qstar,color=GRAY,lw=.9,linestyle=(0,(3,3)))
    duration.plot([.78,1.565],[u*.78-w,u*1.565-w],color=BLUE,lw=1.55)
    duration.plot(qstar,0,marker="o",ms=5.1,mec=BLUE,mfc="white",mew=1.2,zorder=4)
    for tick,x in zip(duration.get_xticklabels(),duration.get_xticks(),strict=True):
        if x == qstar:
            tick.set_fontweight("bold")
    fig.text(.16,.025,"Candidate faster",color=TEAL,fontsize=8.2,ha="left")
    fig.text(.960,.025,"Control faster",color=GRAY,fontsize=8.2,ha="right")
    save(fig,"figureS5.pdf")


def plot_bpi():
    series = pd.read_csv(RESULTS/"main_bpi_figure_points.csv").set_index("reviews")
    fig, ax = plt.subplots(figsize=(4.70,2.76))
    fig.subplots_adjust(left=.186,right=.970,top=.76,bottom=.205)
    axes_style(ax,"y")
    ax.set_xlim(4400,13250)
    ax.set_ylim(2,7.05)
    ax.set_xticks(series.index)
    ax.set_yticks([2,3,4,5,6,7])
    ax.xaxis.set_major_formatter(FuncFormatter(format_count))
    ax.set_xlabel("Reviews at evaluated budgets")
    ax.set_ylabel("Expected net discrepancy\n(% of cohort absolute value)")
    ax.plot(series.index,series.net_pct,lw=1.6,marker="o",ms=5,mfc="white",
            mew=1.15,color=TEAL,label="Independent correction")
    ax.plot(series.index,series.dependence_upper_pct,lw=1.6,marker="D",ms=4.6,
            mfc="white",mew=1.1,color=BLUE,linestyle=(0,(4,1.8)),
            label="Upper bound under unknown dependence")
    ax.axhline(5,color=GRAY,ls=(0,(2.5,2.5)),lw=.9,zorder=1.5)
    ax.text(4530,5.13,"5% net tolerance",color=GRAY,fontsize=8,ha="left",va="bottom")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.03),ncols=1,frameon=False,
              borderaxespad=0,handlelength=2.55,fontsize=8.0,columnspacing=1.65)
    independent=int(series.loc[series.net_pct.le(5)].index.min())
    bound=int(series.loc[series.dependence_upper_pct.le(5)].index.min())
    for budget, metric, offset, color in (
        (independent,"net_pct",(8,7),TEAL),
        (int(series.index[-2]),"dependence_upper_pct",(-1,8),BLUE),
        (bound,"dependence_upper_pct",(-3,-11),BLUE),
    ):
        value=series.loc[budget,metric]
        ax.annotate(f"{value:.2f}%",(budget,value),xytext=offset,textcoords="offset points",
                    ha="right" if offset[0]<0 else "left",
                    va="bottom" if offset[1]>0 else "top",color=color,fontsize=8.5,
                    fontweight="bold" if budget in (independent,bound) else "normal")
    save(fig,"figureS7.pdf")


if __name__=="__main__":
    plot_akaa()
    plot_bpi()
