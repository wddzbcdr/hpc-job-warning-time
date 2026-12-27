"""How late does Slurm write NODE_FAIL? Simulation of the ping logic in slurmctld (controller.c and ping_nodes.c, same rule in 19.05, 20.02, 21.08 and 24.11).
Every P = SlurmdTimeout/3 s the controller makes a pass: a node is set DOWN if its last response is not newer than (time of the previous pass - SlurmdTimeout); it is pinged only if its last response is older than now - P.
job end_time = time of the pass that sets the node DOWN. Output: end minus true loss, and end minus the last heartbeat sample for a given sampling step."""
import numpy as np
rng=np.random.default_rng(1)
def sim(TO=300, reply=(0,2), jitter=(0,2), step=60, n=20000):
    out=[]; P=TO//3
    for _ in range(n):
        S=rng.uniform(20*P,30*P); t=0.; prev=0.; last=0.
        while True:
            dead=prev-TO
            if t>0 and last<=dead: break
            if last<t-P or t==0:                      # not "still alive": ping it
                if t<S: last=np.floor(t+rng.uniform(*reply))
            prev=t; t=t+P+np.floor(rng.uniform(*jitter))
        out.append((t-S, t-S+rng.uniform(0,step)))
    return np.array(out)/60
for lab,kw in {'default 300 s, 60 s heartbeat (Marconi100)':dict(step=60),'default 300 s, 15 s telemetry (Seren)':dict(step=15),'600 s, 60 s heartbeat':dict(TO=600,step=60)}.items():
    x=sim(**kw); q=lambda v: np.quantile(v,[.1,.25,.5,.75,.9]).round(1).tolist(); print(lab,'| end - loss',q(x[:,0]),'| end - last sample',q(x[:,1]),'max',x[:,0].max().round(1))
