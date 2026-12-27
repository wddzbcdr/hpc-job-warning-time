"""Field check only: which formula turns a Theta component name (cX-Yc#s#n#) into the node number used in the job table? Uses records that carry a job id; no job outcome is read."""
import pandas as pd, numpy as np, re, glob
C=['COBALT_JOBID','LOCATION','NODES_USED']; J=pd.concat([pd.read_csv(f,usecols=C) for f in sorted(glob.glob('/tmp/alcf/dl/ANL-ALCF-DJC-THETA_*.csv.gz'))]).drop_duplicates('COBALT_JOBID').set_index('COBALT_JOBID')
def nids(s):
    o=set()
    for x in str(s).split(','):
        a=x.split('-')
        if a[0].isdigit() and a[-1].isdigit(): o.update(range(int(a[0]),int(a[-1])+1))
    return o
E=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/tmp/alcf/tred/20180[2-5].parquet'))]); E=E[(E.COMPONENT_TYPE_STRING=='rt_node')&E.COBALT_JOBID.notna()].drop_duplicates(['COMPONENT_NAME','COBALT_JOBID'])
x=E.COMPONENT_NAME.str.extract(r'^c(\d+)-(\d+)c(\d+)s(\d+)n(\d+)$').astype(float); ok=x.notna().all(axis=1); E=E[ok]; x=x[ok].astype(int); x.columns=list('xycsn'); E['job']=E.COBALT_JOBID.astype(float).astype(int); print(len(E),'node-job pairs; cabinets',x.x.nunique(),x.y.nunique(),'max',x.max().to_dict())
E=E.reset_index(drop=True); x=x.reset_index(drop=True); k=E.job.isin(J.index); print('job id found in the job table',round(k.mean(),3)); E=E[k]; x=x[k]; s=E.sample(min(4000,len(E)),random_state=0).index; L={i:nids(J.LOCATION[E.job[i]]) for i in s}
base=x.c*64+x.s*4+x.n; F={'row*12+col':(x.y*12+x.x)*192+base,'col*2+row':(x.x*2+x.y)*192+base}
for a,b in (('row*12+col',12),): pass
for nm,v in F.items(): print(nm,round(np.mean([int(v[i]) in L[i] for i in s]),3))
print('share of the machine a job uses on average',round(np.mean([len(L[i]) for i in s])/4392,3))
