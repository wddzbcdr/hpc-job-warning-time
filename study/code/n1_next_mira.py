"""Addendum D on Mira (exploratory: the raw counts were seen before). Signals: WARN or FATAL events on the same compute card (main), or on the same node board."""
import sys,json; sys.path.insert(0,'/tmp/work/code'); from n0_next import *
T0=pd.Timestamp('2013-01-01'); j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); j['S']=(j.t-T0).dt.total_seconds(); j['a']=(j.START_TIMESTAMP-T0).dt.total_seconds(); j['u']=j.COBALT_JOBID; L=j.LOCATION_x; CARD=r'^(R[0-9A-Z]{2}-M[01]-N\d\d-J\d\d)'; BOARD=r'^(R[0-9A-Z]{2}-M[01]-N\d\d)'
F=pd.read_parquet('/tmp/alcf/red/fatal.parquet',columns=['LOCATION','t']); F['s']=(F.t-T0).dt.total_seconds(); W=pd.read_parquet('/tmp/alcf/red/warn_cards.parquet'); res=[]
j['hw']=L.str.extract(CARD,expand=False); J=j[j.hw.notna()&(j.S>j.a)]; want=set(J.hw); f=F.assign(hw=F.LOCATION.str.extract(CARD,expand=False)); f=f[f.hw.isin(want)]
for nm,E in (('WARN or FATAL',pd.concat([W.rename(columns={'card':'hw'})[['hw','s']],f[['hw','s']]])),('WARN only',W.rename(columns={'card':'hw'})[['hw','s']]),('FATAL only',f[['hw','s']])):
    sig={k:np.sort(x.values) for k,x in E.groupby('hw').s}; R=classify(J,sig); res.append(report(R,'Mira, compute card, '+nm)); 
    if nm=='WARN or FATAL': R.to_parquet('/tmp/alcf/red/next_card.parquet'); long=J[J.S-J.a>=3600*3]; res.append(report(classify(long,sig),'   jobs that ran 3 h or more')); res.append(report(classify(J,sig,X=300.),'   X = 5 min'))
json.dump(res,open('/tmp/work/n1_mira.json','w'),default=float)
