# month-wide extraction (nothing is printed): node-failure events, then console/messages/consumer lines of the failing nodes within -90..+30 min
import tarfile, re, pickle, sys, time, collections
from datetime import datetime
t0=time.time(); want=re.compile(rb'\|(ec_heartbeat_stop|ec_node_failed|ec_heartbeat_start|ec_node_unavailable|ec_node_available|ec_node_halt|ec_node_info|ec_l0_node_dwn|ec_l0_node_up)\|'); node=re.compile(rb'c\d+-\d+c\d+s\d+n\d+')
def ts(b):
    try: return datetime.fromisoformat(b[:32].decode()).timestamp()
    except Exception: return None
tf=tarfile.open('/tmp/cray/dl/HPCLogs.tar.gz','r|gz'); ev=open('/tmp/cray/events_month.txt','wb'); fail=collections.defaultdict(list); bad=0
con=open('/tmp/cray/console_near.txt','wb'); names=[]
fast=None
for m in tf:
    n=m.name
    if not m.isfile(): continue
    if '/Events/' in n:
        for l in tf.extractfile(m):
            k=want.search(l)
            if not k: continue
            if k.group(1) in (b'ec_node_info',b'ec_node_halt',b'ec_l0_node_dwn',b'ec_l0_node_up',b'ec_node_available'): ev.write(l); continue
            ev.write(l); t=ts(l.split(b' ',1)[0]); 
            if t is None: bad+=1; continue
            if k.group(1) in (b'ec_heartbeat_stop',b'ec_node_failed',b'ec_node_unavailable'):
                for q in set(node.findall(l.split(b'|svc:')[-1])): fail[q].append(t)
        continue
    if '/P0-Set/' in n:
        base=n.rsplit('/',1)[1]
        if not base.startswith(('console','consumer','messages')): continue
        names.append((base,m.size)); c=0
        # keep every line that names a failing node and lies in the window; time prefix parsed only when the node matches
        for l in tf.extractfile(m):
            k=node.search(l[:120])
            if not k: continue
            q=k.group(0); w=fail.get(q)
            if not w: continue
            t=ts(l.split(b' ',1)[0])
            if t is None: bad+=1; continue
            if any(-5400<=t-x<=1800 for x in w): con.write(base.encode()+b' '+l); c+=1
        print(base,m.size,c,round(time.time()-t0),flush=True)
    if '/SEDC/' in n: break
pickle.dump((dict(fail),names,bad),open('/tmp/cray/fail.pkl','wb')); print('done',len(fail),bad,round(time.time()-t0))
