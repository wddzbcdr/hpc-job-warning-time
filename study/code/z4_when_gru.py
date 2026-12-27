"""Addendum V, step 4 (Stampede): a recurrent network (GRU, 32 units) on the last 12 half-hourly rows, every series relative to the pair's own past.
usage: z4_when_gru.py cut|blocks"""
import sys, time; sys.path.insert(0,'/mnt/project-files/paper2/code'); from z_when import *; import jax, jax.numpy as jnp
O='/tmp/work/when/'; MODE=sys.argv[1]; T0=time.time(); say=lambda *x: print(*x,round(time.time()-T0),flush=True); K=12; HID=32; FLOOR=np.array([1,.1,.1,.5,.01,1,.1])
A=pd.read_parquet(O+'pairs.parquet'); W=pd.read_parquet(O+'rows.parquet'); m=A.set_index('pid'); W['kind']=m.kind.reindex(W.pid).values; W['part']=m.part.reindex(W.pid).values.astype(int); U=W[W.kind.str.startswith('loss')].reset_index(drop=True); z=np.load(O+'series.npz'); st,en,t,X=[z[k] for k in ('st','en','t','X')]; SEG=np.searchsorted(st,U.row.values,'right')-1
@njit(cache=True)
def sequence(X,t,s0,rows,floor,K):
    n,m=len(rows),X.shape[1]; Z=np.zeros((n,K,2*m),np.float32)
    for q in range(n):
        i=rows[q]; s=s0[q]
        for c in range(m):
            k=0; a=0.; b=0.
            for j in range(s,i):
                x=X[j,c]
                if x==x: k+=1; a+=x; b+=x*x
            if k<3: continue
            mu=a/k; sd=np.sqrt(max(b/k-mu*mu,0.))+floor[c]
            for g in range(K):
                j=i-(K-1-g)
                if j>=s and t[i]-t[j]<=1800*(K-1-g)+300 and X[j,c]==X[j,c]: Z[q,g,c]=min(max((X[j,c]-mu)/sd,-5.),5.); Z[q,g,m+c]=1.
    return Z
def init(key,d):
    k=jax.random.split(key,4); s=lambda k,a,b: jax.random.normal(k,(a,b))*np.sqrt(1./a); return dict(W=s(k[0],d,3*HID),U=s(k[1],HID,3*HID),b=jnp.zeros(3*HID),o=s(k[2],HID,1),c=jnp.zeros(1))
def logit(p,x,key=None,rate=.2):
    def cell(h,v):
        r,u=jnp.split(jax.nn.sigmoid(v@p['W'][:,:2*HID]+h@p['U'][:,:2*HID]+p['b'][:2*HID]),2,-1); n=jnp.tanh(v@p['W'][:,2*HID:]+(r*h)@p['U'][:,2*HID:]+p['b'][2*HID:]); h=(1-u)*h+u*n; return h,None
    h,_=jax.lax.scan(cell,jnp.zeros((x.shape[0],HID)),jnp.swapaxes(x,0,1))
    if key is not None: h=h*jax.random.bernoulli(key,1-rate,h.shape)/(1-rate)
    return (h@p['o']+p['c'])[:,0]
def loss(p,x,y,w,key=None): l=logit(p,x,key); return (w*(jnp.logaddexp(0,l)-y*l)).sum()/w.sum()
@jax.jit
def step(p,a,x,y,w,key,i):
    g=jax.grad(loss)(p,x,y,w,key); m_=jax.tree.map(lambda m,g:.9*m+.1*g,a[0],g); v_=jax.tree.map(lambda v,g:.999*v+.001*g*g,a[1],g); p=jax.tree.map(lambda p,m,v:p-.001*(m/(1-.9**i))/(jnp.sqrt(v/(1-.999**i))+1e-8),p,m_,v_); return p,(m_,v_)
vloss,score=jax.jit(loss),jax.jit(logit)
def fit(V,seed):
    """stop at the epoch with the lowest loss on the last fifth of the training incidents"""
    q=V.groupby('inc').part.min().sort_values(kind='stable'); S0=m.S.reindex(V.pid).values; first=pd.Series(S0[V.cell.values<2]).groupby(V.inc.values[V.cell.values<2]).min().sort_values(); hold=set(first.index[int(.8*len(first)):]); h=V.inc.isin(hold).values; s0=st[np.searchsorted(st,V.row.values,'right')-1]; Z=sequence(X,t,s0,V.row.values,FLOOR,K); y=V.y.values.astype('f4'); w=V.w.values.astype('f4'); tr=np.flatnonzero(~h); rng=np.random.default_rng(seed); key=jax.random.PRNGKey(seed); p=init(key,Z.shape[2]); a=(jax.tree.map(jnp.zeros_like,p),jax.tree.map(jnp.zeros_like,p)); i=0; best=(np.inf,None,0); zh,yh,wh=jnp.asarray(Z[h]),jnp.asarray(y[h]),jnp.asarray(w[h]); curve=[]
    for ep in range(30):
        o=rng.permutation(tr)
        for b in range(0,len(o)-255,256): j=o[b:b+256]; i+=1; key,k=jax.random.split(key); p,a=step(p,a,Z[j],y[j],w[j],k,i)
        v=float(vloss(p,zh,yh,wh)); curve.append(round(v,4)); 
        if v<best[0]: best=(v,p,ep+1)
    return best[1],best[2],curve
def predict(p,rows,seg):
    out=np.empty(len(rows),'f4')
    for b in range(0,len(rows),65536): r=rows[b:b+65536]; x=sequence(X,t,st[seg[b:b+65536]],r,FLOOR,K); n=len(r); x=np.concatenate([x,np.zeros((65536-n,)+x.shape[1:],'f4')]) if n<65536 else x; out[b:b+n]=np.asarray(score(p,x))[:n]
    return out
rng=np.random.default_rng(0); L=[]
if MODE=='cut':
    k=(U.part>=12).values; E=U[k]
    for s in (0,1,2): V=weights(U[~k],A,s); p,ep,c=fit(V,s); L.append(compare(when(E,predict(p,E.row.values,SEG[k])),A)); say('seed',s,'stopped after epoch',ep,'validation loss',c)
else:
    for s in (0,1,2):
        q=np.full(len(U),np.nan)
        for b in range(10): k=(U.part//2==b).values; V=weights(U[~k],A,s); p,ep,c=fit(V,s); q[k]=predict(p,U.row.values[k],SEG[k]); say('seed',s,'block',b,'epoch',ep)
        L.append(compare(when(U,q),A))
o,g=summary(L,rng); o.update(system='Stampede',design={'cut':'first 60% -> later 40%','blocks':'ten blocks in turn'}[MODE],model='GRU'); g.to_csv(O+f'gru_{MODE}_incidents.csv'); pd.DataFrame([o]).to_csv(O+f'v_gru_{MODE}.csv',index=False); say(o)
b=pd.read_csv(O+{'cut':'v1_incidents.csv','blocks':'v3_incidents.csv'}[MODE]).set_index('inc').d; x=(g.d-b).dropna(); say('network minus trees',[round(float(v),3) for v in ci(x,rng)],len(x))
