"""Make Fig. S1 using the archived paired bootstrap estimates from w1_effective_lead.py.
Usage: python paired.py RESULTS_DIR OUTPUT_DIR
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
source, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
df = pd.read_csv(source/'effective/w1_paired.csv')
df = df[df.lead==15].set_index(['system','clock'])
keys=[('m100','L'),('m100','E'),('mira','E'),('theta','E')]
df=df.loc[keys].copy()
assert len(df)==4 and np.allclose(df.to_loss-df.to_record,df.difference)
assert (df.lo<df.difference).all() and (df.difference<df.hi).all()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'xtick.color':'#3C4651','axes.edgecolor':'#9BADBD','text.color':'#152435'})
fig=plt.figure(figsize=(6.22,2.14))
ax=fig.add_axes([.355,.245,.392,.595])
ax.set(xlim=(-12,62),ylim=(-.5,3.5),yticks=[])
ax.set_xticks(np.arange(-10,61,10))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:str(int(x)).replace('-', '−')))
ax.tick_params(axis='x',labelsize=7.2,length=2.6)
ax.set_axisbelow(True)
ax.grid(axis='x',lw=.56,color='#E0E6EB')
ax.axvline(0,lw=.95,color='#475462')
ax.set_xlabel('Difference in coverage (percentage points)',fontsize=8,labelpad=4.4)
for x,head,align in [(.006,'System and reference time','left'),(.318,'n','right'),(.355,'Paired difference','left'),(.987,'Estimate [95% CI]','right')]:
    fig.text(x,.931,head,ha=align,va='center',fontsize=8.1,fontweight='bold')
fig.add_artist(plt.Line2D([.006,.99],[.863,.863],transform=fig.transFigure,lw=.85,color='#556675'))
label=['Marconi100, label','Marconi100, job end','Mira, job end','Theta, job end']
for j,(_,r) in enumerate(df.iterrows()):
    y=3-j
    fy=.245+.595*(y+.5)/4
    lo, v, hi=100*np.array([r.lo,r.difference,r.hi])
    color='#125FAE' if j==0 else '#273C54'
    ax.errorbar([v],[y],xerr=np.array([[v-lo],[hi-v]]),fmt='s' if j==0 else 'o',capsize=2.6,
                markeredgecolor=color,markeredgewidth=.9,color=color,lw=1.4,ms=4.2,mfc=color,zorder=4)
    fig.text(.006,fy,label[j],va='center',color=color,fontsize=8.1)
    fig.text(.318,fy,str(int(r.incidents)),va='center',ha='right',fontsize=8.1)
    fig.text(.987,fy,f'{v:.1f}  [{lo:.1f}, {hi:.1f}]'.replace('-','−'),va='center',ha='right',fontsize=8.2,color=color)
fig.savefig(out/'fig_paired.pdf',bbox_inches='tight',pad_inches=.025,metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
