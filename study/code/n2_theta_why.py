"""Exploratory: why do the job-only models show a time signal on Theta? Within-job comparison of single features and of the score with one feature held fixed."""
import sys; src=open('/tmp/work/code/n1_who_when.py').read(); sys.argv=['x','theta','wall']; exec(compile(src[:src.index("T=[]\nfor nm,s in NAMES:")],'n1','exec'))
import pickle; sys.path.insert(0,'/tmp/work/code'); import fasttree3; M=pickle.load(open(P+'models.pkl','rb')); st=z['st']; sc=np.vstack([np.zeros((1,st.shape[1]),'i4'),np.cumsum(st,0,dtype='i4')])
def feat(x):
    j=x.job.values if 'job' in x else None; h=x.h.values; u=holder[x.unit.values]; el=h-x.a.values/3600; w=x.wall.values/3600; return np.c_[el,x.nodes.values,w,w-el,sc[h,u]-sc[np.maximum(h-24,0),u]].astype('f4')
L_=L.set_index('pid'); R['nodes'],R['wall']=L_.nodes.reindex(R.pid).values,L_.wall.reindex(R.pid).values; K['nodes'],K['wall']=jn[K.job.values],jw[K.job.values]; XR,XK=feat(R),feat(K)
def rep(name,a,b):
    o=[]
    for late in (False,True): w,k=when(R,a),when(K,b); q,m=meta_R.loc[w.index],meta_K.loc[k.index]; x=mean_ci(w.values[q.late.values==late],q.inc.values[q.late.values==late]); y=mean_ci(k.values[m.late.values==late],m.inc.values[m.late.values==late]); o+=[round(x[0],3),round(y[0],3),round(x[0]-y[0],3)]
    print(f'{name:28s} selection when/age/excess {o[:3]}  later {o[3:]}')
for i,n in enumerate(['elapsed','nodes','wall','left','starts24']): rep(n,XR[:,i],XK[:,i])
for s in (0,1,2):
    f=fasttree3.flatten(M[('job',s,'f')]); g=lambda X: fasttree3.score(f,X.astype('f4'),[0,1,2,3,4]).astype(float); rep(f'final job model, seed {s}',g(XR),g(XK)); A,B=XR.copy(),XK.copy(); A[:,4]=B[:,4]=1; rep('  starts24 fixed at 1',g(A),g(B)); A,B=XR.copy(),XK.copy(); A[:,1]=B[:,1]=256; rep('  nodes fixed at 256',g(A),g(B)); A,B=XR.copy(),XK.copy(); A[:,[2]]=B[:,[2]]=24; A[:,3]=24-A[:,0]; B[:,3]=24-B[:,0]; rep('  requested time fixed at 24 h',g(A),g(B))
v=R[(R.lead>=H0)&(R.lead<=H1)].groupby('pid').first(); print('losses later: nodes',v[v.late].nodes.describe().round(0).to_dict(),'wall h',(v[v.late].wall/3600).describe().round(1).to_dict()); c=K.groupby('pid').first(); print('controls later: nodes',c[c.late].nodes.describe().round(0).to_dict(),'wall h',(c[c.late].wall/3600).describe().round(1).to_dict())
