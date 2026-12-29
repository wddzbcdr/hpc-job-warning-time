"""Rebuild Figures 1, 6 and 8 from archived analysis results only.

    python3 redraw_extra.py study/results output

Requires Python 3.10+, matplotlib 3.7+, pandas 1.5+ numpy 1.23+ and pyarrow.
No raw traces, trained models, or network access are required. CSVs are read
directly and never modified. All output is vector PDF with embedded text.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, SOFT, GRID = "#191919", "#52575c", "#e0e3e7"
BLUE, ORANGE, AQUA, PLUM, BROWN, VIOLET = "#176ac3", "#ca5317", "#008d76", "#9b2d6f", "#8a4b12", "#6141c6"
W = 5.16  # approximately the width of the text area when printed in the article
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.6, "text.color": INK,
    "axes.edgecolor": SOFT, "axes.labelcolor": INK, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .45,
    "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": .55, "ytick.major.width": .55, "xtick.major.pad": 2,
    "ytick.major.pad": 2, "pdf.fonttype": 42, "hatch.linewidth": .65,
    "axes.titlesize": 8.2, "axes.titleweight": "bold", "axes.titlepad": 4,
    "mathtext.fontset": "dejavusans",
})


def save(fig, dest, name):
    fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def overview(dest):
    """The three columns read left to right within each research question."""
    rows = [
        ("How much warning\ntime is usable?",
         "Align node loss, job end\nand monitoring labels.",
         "Check power readings and\nshift the estimated loss time."),
        ("Which job is at risk,\nand when?",
         "Compare scores across jobs\nand within the same job.",
         "Match jobs by age and size.\nAdd known signals."),
        ("Which predictor\nshould be selected?",
         "Apply four criteria at the\nsame notification budget.",
         "Compare with random alert\nplacement on later data."),
        ("What is saved, and\nhow much evidence\nis needed?",
         "Compare work saved with\ncheckpoint costs and vary\nthe length of the record.",
         "Use a fixed schedule as the\nbaseline. Simulate predictors\nwith known performance.")]
    fig = plt.figure(figsize=(W, 2.20))
    w, h = fig.get_size_inches() * 72
    a = fig.add_axes((0,0,1,1), xlim=(0,w), ylim=(0,h))
    a.axis("off")
    xx = [2, 106, 235]
    a.plot([1,w-1], [h-18,h-18], lw=1, color=INK)
    for x, title in zip(xx, ("Research question", "Comparison", "Check")):
        a.text(x, h-8, title, va="center", fontsize=8.3, fontweight="bold")
    yy = [h-18,h-50,h-82,h-114,1]
    for i,row in enumerate(rows):
        y = (yy[i]+yy[i+1])/2
        a.text(xx[0], y, f"RQ{i+1}", fontsize=7.6, color=BLUE, fontweight="bold", va="center")
        for j,t in enumerate(row):
            a.text(xx[j]+(22 if j==0 else 0), y, t, fontsize=7.45, linespacing=1.2, va="center")
        a.plot([1,w-1],[yy[i+1]]*2,lw=.7,color=GRID if i<3 else SOFT)
    save(fig, dest, "fig_overview")


def opportunity(src, dest):
    """Display the archived equal-incident-weight estimates, without re-rounding the input files."""
    d = pd.concat([pd.read_parquet(src / "ceiling/e3_ceiling.parquet"),
                   pd.read_parquet(src / "ceiling/e4_theta_ceiling.parquet")],ignore_index=True)
    names = {"Marconi100, last sign of life":"Marconi100", "Mira, first fatal event":"Mira",
             "Theta, fatal machine check":"Theta", "Seren":"Seren", "MIT Supercloud":"MIT Supercloud",
             "Lisa":"SURF Lisa", "Adastra":"Adastra", "CC-IN2P3 (loss in core-hours)":"CC-IN2P3"}
    d = d[d.system.isin(names)].assign(name=lambda z:z.system.map(names),v=lambda z:z["inc>=15"])
    e = pd.concat([d,pd.read_csv(src / "ceiling/more_systems.csv")],ignore_index=True)
    e = e.drop_duplicates("name",keep="last").sort_values("v")
    assert len(e)==12
    ci = [list(map(float,str(c).strip("[]()").replace(","," ").split())) for c in e["inc>=15_ci"]]
    colors = {"Marconi100":BLUE,"Mira":ORANGE,"Theta":AQUA,"Stampede":PLUM,"Intrepid":BROWN}
    fig = plt.figure(figsize=(W, 2.76))
    a = fig.add_axes((.178,.168,.276,.728))
    b = fig.add_axes((.697,.168,.292,.728))
    y = np.arange(len(e))
    cc = [colors.get(n, SOFT) for n in e["name"]]
    a.hlines(y,[c[0] for c in ci],[c[1] for c in ci],color=cc,lw=1.7,alpha=.48)
    a.scatter(e.v,y,s=23,c=cc,edgecolors="white",linewidths=.7,zorder=4,clip_on=False)
    for i,(v,n) in enumerate(zip(e.v,e.incidents)):
        a.text(1.275,i,f"{v:.0%}",va="center",ha="right",fontsize=7.2)
        a.text(1.532,i,f"{int(n)}",va="center",ha="right",fontsize=7.2,color=SOFT)
    a.set_yticks(y,e["name"],color=INK)
    a.set_xlim(0,1.005)
    a.set_ylim(-.5,len(e)-.5)
    a.set_xticks([0,.25,.5,.75,1])
    a.xaxis.set_major_formatter(PercentFormatter(1,0))
    a.set_xlabel("Mean job share")
    a.text(1.53,len(e)-.04,"Incidents",fontsize=7.0,color=SOFT,ha="right",va="bottom")
    a.set_title("Jobs running for ≥15 min",loc="left",x=-.18)
    a.grid(axis="y",visible=False)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0,pad=3)
    q = pd.read_csv(src / "ceiling/e7_long_leads.csv")
    dash = {"Marconi100":(0,(1,1.4)),"Stampede":(0,(4.5,1.65,1.2,1.65)),"Mira":(0,(4.5,1.65)),"Theta":"-"}
    for s in ("Theta","Mira","Stampede","Marconi100"):
        g = q[q.system==s]
        b.plot(g.minutes,g.running,color=colors[s],ls=dash[s],lw=1.55,label=s)
    b.legend(frameon=True,framealpha=1,edgecolor="none",fontsize=7.1,loc="lower left",handlelength=2.6,borderaxespad=.2,handletextpad=.6)
    b.axvline(15,ymin=.305,color=SOFT,lw=.65,ls=(0,(3,2)),zorder=1)
    b.set_xscale("log")
    b.set_xticks([1,15,120,360,1440],["1 min","15 min","2 h","6 h","24 h"])
    b.minorticks_off()
    b.set_xlim(1,3200)
    b.set_ylim(0,1.045)
    b.yaxis.set_major_formatter(PercentFormatter(1,0))
    b.set_xlabel("Lead time")
    b.set_title("Jobs running at warning",loc="right")
    print("Fig. 6:", list(zip(e["name"], e.incidents.astype(int),e.v.round(4))))
    save(fig,dest,"fig_opportunity")


def curve(src,dest):
    d = pd.read_csv(src/"clock/f1_curve.csv")
    graph = pd.read_csv(src/"graafe/curve.csv")
    d = d.merge(graph,on=["lo","hi"],validate="one_to_one")
    assert len(d)==12
    med = pd.read_csv(src/"clock/r3_all_systems.csv").set_index("record").at["Marconi100, monitoring label","median"]
    x=np.arange(len(d))
    k=int((d.hi<=0).sum())
    assert (d.loc[k:,"hi"]-d.loc[k:,"lo"]==10).all()
    fig = plt.figure(figsize=(W,2.43))
    a = fig.add_axes((.104,.235,.892,.736))
    a.axvspan(k-.5,k-.5+med/10,color="#e7e8e9",lw=0,zorder=0)
    a.axhline(.5,color=SOFT,lw=.65)
    a.axvline(k-.5,color=INK,lw=.82)
    series = [("A","Job history","#af7700","o"),("B","Sensors",VIOLET,"s"),
              ("C","Both",SOFT,"^"),("G","GRAAFE",INK,"D")]
    for col,name,color,m in series:
        a.fill_between(x,d[col+"lo"].to_numpy(),d[col+"hi"].to_numpy(),color=color,alpha=.102,lw=0)
        a.plot(x,d[col],color=color,marker=m,ms=4.05,mec="white",mew=.62,lw=1.36)
        v=d[col].iloc[-1]
        target=v+{"C":-.015,"G":.015}.get(col,0)
        a.text(x[-1]+.26,target,name,va="center",fontsize=7.25)
    labels=[]
    for lo,hi in zip(d.lo,d.hi):
        scale,unit=(60,"h") if max(abs(lo),abs(hi))>90 else (1,"min")
        a1,a2=sorted([abs(lo)/scale,abs(hi)/scale])
        labels.append(f"{a1:g}–{a2:g} {unit}")
    a.set_xticks(x,labels,rotation=44,ha="right",rotation_mode="anchor",fontsize=7.0)
    a.text(k-.5+med/20,.982,"Median\nlabel delay",ha="center",va="top",fontsize=7.1,linespacing=1.07)
    a.text((k-1)/2,.962,"Before node loss",ha="center",va="top",fontsize=7.5)
    a.text(12,.962,"After node loss",ha="center",va="top",fontsize=7.5)
    a.set_xlim(-.53,13.28)
    a.grid(axis="x",visible=False)
    a.set_ylim(.39,1.01)
    a.set_yticks([.4,.5,.6,.7,.8,.9,1])
    a.set_ylabel("AUROC")
    print("Fig. 8: median delay %.4f min, post-loss sensor series" % med, d.B.tail(3).tolist())
    save(fig,dest,"fig_curve")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    overview(args.output)
    opportunity(args.results,args.output)
    curve(args.results,args.output)
