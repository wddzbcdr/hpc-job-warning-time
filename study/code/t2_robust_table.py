"""LaTeX rows of the robustness table from robust2/summary.csv (r4_robust_table.py) and the runs with a guard and with tasks on Mira."""
import pandas as pd, os
R='/tmp/work/robust2/'; O=pd.read_csv(R+'summary.csv'); extra=[]
for n in ('guard15',):
    for s,f in (('mira',R+f'mira_{n}_choice.csv'),('theta',R+f'theta_{n}_choice.csv'),('stampede',R+f'stampede_{n}_choice.csv'),('m100',R+f'm100_choice_seed0_{n}.csv')):
        d=pd.read_csv(f)
        for st,g in d.groupby('standard',sort=False): extra.append(dict(setting=n,system=s,standard=st,choices=len(g),deployed=int((g.pick!='none').sum()),later=g.later.sum(),expected=g.expected.sum(),saved=g.saved.sum(),spent=g.spent.sum()))
d=pd.read_csv(R+'mira_task_choice.csv')
for st,g in d.groupby('standard',sort=False): extra.append(dict(setting='task',system='mira',standard=st,choices=len(g),deployed=int((g.pick!='none').sum()),later=g.later.sum(),expected=g.expected.sum()))
O=pd.concat([O,pd.DataFrame(extra)],ignore_index=True); N=[('base','Setting of the paper'),('late5','Window ends 5 minutes before the loss'),('late30','Window ends 30 minutes before the loss'),('early60','Window begins 60 minutes before the loss'),('early180','Window begins 3 hours before the loss'),('early1440','Window begins 24 hours before the loss'),('gap10','Incidents merged within 10 minutes'),('gap60','Incidents merged within 60 minutes'),('gap180','Incidents merged within 3 hours'),('merge30','Notifications merged within 30 minutes'),('merge120','Notifications merged within 2 hours'),('phi10','Checkpoint of 10\\% of the memory'),('phi100','Checkpoint of all memory'),('never','No checkpoints without a warning'),('half','Half the interval'),('double','Twice the interval'),('guard15','Guard of 15 minutes'),('task','Mira: lost task instead of lost job'),('unit','First version of the tests'),('Sminus5','Loss times 5 minutes earlier'),None,('Splus5','Loss times 5 minutes later'),('Splus15','Loss times 15 minutes later')]
g=lambda n,s,st,c: (lambda x: x[c].iloc[0] if len(x) else None)(O[(O.setting==n)&(O.system==s)&(O.standard==st)])
for r in N:
    if r is None: print('\\midrule'); continue
    n,t=r; c=[]
    e,x=g(n,'m100','events','later'),g(n,'m100','events','expected'); c.append('' if e is None else f'{int(e)} ({x:.1f})')
    for s in ('m100','mira','theta','stampede'):
        for st in ('test 1','tests 1 and 2'):
            v=g(n,s,st,'deployed'); c.append('' if v is None else str(int(v)))
    e,x=g(n,'stampede','test 1','later'),g(n,'stampede','test 1','expected'); c.append('' if e is None else f'{int(e)} ({x:.1f})')
    print(t+' & '+' & '.join(c)+'\\\\')
print(O[O.setting=='unit'].round(2).to_string())
