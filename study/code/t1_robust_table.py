"""LaTeX rows of the robustness table from results/robust/summary.csv"""
import pandas as pd
d=pd.read_csv('/mnt/project-files/paper2/results/robust/summary.csv').set_index(['set','system']); N=dict(base='Setting of the paper',late5='Window ends 5 minutes before the loss',late30='Window ends 30 minutes before the loss',early60='Window begins 60 minutes before the loss',early180='Window begins 3 hours before the loss',early1440='Window begins 24 hours before the loss',gap10='Incidents merged within 10 minutes',gap60='Incidents merged within 60 minutes',gap180='Incidents merged within 3 hours',merge30='Notifications merged within 30 minutes',merge120='Notifications merged within 2 hours',phi10='Checkpoint of 10\\% of the memory',phi100='Checkpoint of all memory',Sminus5='Loss times 5 minutes earlier',Splus5='Loss times 5 minutes later',Splus15='Loss times 15 minutes later')
for k,n in N.items():
    if k=='Splus15': print('\\midrule')
    print(n+' & '+' & '.join(f"{int(d.loc[(k,s),'ev_later'])} & {int(d.loc[(k,s),'gate1'])} & {int(d.loc[(k,s),'both'])}" for s in ('m100','mira','theta'))+'\\\\')
