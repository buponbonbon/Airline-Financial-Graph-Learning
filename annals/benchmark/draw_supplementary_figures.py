"""Refresh Figure S1 and Figure S2 from the bundled aggregate results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
INK = "#20282D"
MUTED = "#50606A"
GRID = "#DDE3E7"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.edgecolor": MUTED,
    "axes.linewidth": .65,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save(fig, name):
    fig.savefig(BASE.parent / name, facecolor="white")
    plt.close(fig)


def workload_profiles():
    profiles = pd.read_csv(RESULTS / "supplement_workload_counts.csv")
    cohorts = {
        "bpi_previous": "BPI",
        "tyreso_previous": "Tyresö, earlier",
        "tyreso_later": "Tyresö, later",
        "ylojarvi_previous": "Ylöjärvi",
        "inkoo": "Inkoo",
        "kirkkonummi": "Kirkkonummi",
        "akaa": "Akaa",
        "ita_uusimaa": "Itä-Uusimaa",
    }
    rates = ((1., "a  100%"), (.9, "b  90%"), (.8, "c  80%"))
    statuses = (
        ("tied", "Tied", "#BEC9D0", ""),
        ("fewer", "Candidate fewer", "#006E65", ""),
        ("more", "Candidate more", "#E3B1A3", "///"),
    )
    y = np.arange(len(cohorts))
    fig, axes = plt.subplots(1, 3, figsize=(5.05, 3.35), sharey=True)
    fig.subplots_adjust(left=.25, right=.98, top=.88, bottom=.20, wspace=.30)
    for ax, (rate,title) in zip(axes,rates,strict=True):
        group = profiles.loc[profiles.p_review.eq(rate)].set_index("cohort").loc[list(cohorts)]
        assert group.profiles.eq(126).all()
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlim(0,126)
        ax.set_xticks([0,60,120])
        ax.set_ylim(len(cohorts)-.55,-.45)
        ax.set_yticks(y, list(cohorts.values()))
        ax.tick_params(axis="both", length=0, pad=4)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.55, color=GRID)
        left = np.zeros(len(cohorts))
        for column, _, color, hatch in statuses:
            edge = "#57433F" if hatch else color
            counts = group[column].to_numpy()
            visible = counts > 0
            ax.barh(y[visible],counts[visible],left=left[visible],height=.48,
                    color=color,edgecolor=edge,hatch=hatch,linewidth=.35 if hatch else 0)
            left += counts
        for yy, count in zip(y,left,strict=True):
            ax.text(count+2.1,yy,str(int(count)),va="center",fontsize=7.5,color=MUTED)
    fig.supxlabel("Profiles for which both menus qualify (of 126 per cohort)",y=.112,fontsize=8.4)
    fig.legend(
        handles=[Patch(facecolor=c,edgecolor="#57433F" if h else c,hatch=h,label=label)
                 for _,label,c,h in statuses],
        loc="lower center",bbox_to_anchor=(.53,.015),ncols=3,
        frameon=False,handlelength=1.25,columnspacing=1.1,fontsize=8,
    )
    save(fig,"figureS1.pdf")


def benchmark_coverage():
    policies = [
        ("Outside-option listwise", "full_option", "full"),
        ("Listwise, same fitting sample", "matched_listwise", "matched_listwise"),
        ("Factorized support", "factorized_support", None),
        ("Existing weighted boosting", None, "direct_boosted_times_amount"),
        ("CatBoost, undersampled", "catboost_undersample", "catboost_undersample"),
        ("TabM", "tabm", "tabm"),
        ("TabICLv2", "tabiclv2", "tabiclv2"),
        ("Calibrated top-K, LightGBM", "zhang_lightgbm_topk", "zhang_lightgbm_topk"),
    ]
    panels = (("bpi", "A   BPI", 4, .525), ("dinuba", "B   Dinuba", 3, .068))
    fig = plt.figure(figsize=(6.40,4.72))
    for site_index,(site,title,digits,bottom) in enumerate(panels,1):
        data = pd.read_csv(RESULTS / f"{site}_medians.csv")
        rows = []
        names = []
        for policy in policies:
            family = policy[site_index]
            if family is None:
                continue
            chosen = data.loc[data.family.eq(family)].sort_values("coverage")
            assert chosen.coverage.to_list() == [.3,.5,.7]
            row = np.r_[chosen.net_pct.to_numpy(),chosen.gross_pct.to_numpy(),
                        chosen.loc[chosen.coverage.eq(.5),"value_pct"].item()]
            assert np.isfinite(row).all()
            names.append(policy[0])
            rows.append(row)
        matrix = np.stack(rows)
        minima = matrix[:,:6].min(axis=0)
        ax = fig.add_axes((.035,bottom,.94,.410),xlim=(0,12.15),ylim=(7.12,-1.9))
        ax.set_axis_off()

        ax.text(0,-1.62,title,ha="left",va="center",fontsize=10.1,fontweight="bold")
        ax.text(5.72,-1.18,"Net discrepancy (%)",ha="center",va="center",fontsize=8.5,fontweight="bold")
        ax.text(8.85,-1.18,"Gross discrepancy (%)",ha="center",va="center",fontsize=8.5,fontweight="bold")
        ax.text(11.17,-1.18,"Value (%)",ha="center",va="center",fontsize=8.5,fontweight="bold")
        centers = [4.72,5.72,6.72,7.85,8.85,9.85,11.17]
        labels = ["30%","50%","70%","30%","50%","70%","50%"]
        ax.text(0,-.52,"Policy",va="center",fontsize=8.3,fontweight="bold")
        for x,label in zip(centers,labels,strict=True):
            ax.text(x,-.52,label,ha="center",va="center",fontsize=8.3,color=MUTED)
        ax.hlines([0,len(names)],0,12.0,linewidths=.7,colors=MUTED)
        ax.vlines([4.18,7.29,10.43],-.03,len(names),linewidths=.60,colors=GRID)
        for n,(name,row) in enumerate(zip(names,matrix,strict=True)):
            if n % 2:
                ax.add_patch(Rectangle((0,n),12.,1,facecolor="#F5F7F8",linewidth=0))
            ax.text(.08,n+.5,name,ha="left",va="center",fontsize=8.5)
            for col,(x,value) in enumerate(zip(centers,row,strict=True)):
                best = col < 6 and value == minima[col]
                if best:
                    ax.add_patch(Rectangle((x-.47,n+.10),.94,.80,
                                           facecolor="#DCEFE9",edgecolor="#437567",
                                           linewidth=.68))
                ax.text(x,n+.5,f"{value:.{digits}f}",ha="center",va="center",
                        fontsize=8.6,fontweight="bold" if best else "normal")
    fig.text(.045,.027,"Column headers give nominal automatic case coverage.",
             color=MUTED,fontsize=7.8)
    fig.legend(handles=[Patch(facecolor="#DCEFE9",edgecolor="#437567",
                              linewidth=.68,label="Lowest loss in the column")],
               loc="lower right",bbox_to_anchor=(.976,.009),frameon=False,
               fontsize=7.8,handlelength=1.4)
    save(fig,"figureS2.pdf")


if __name__ == "__main__":
    workload_profiles()
    benchmark_coverage()
