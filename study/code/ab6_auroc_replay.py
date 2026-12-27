"""Addendum Y4, follow-up: the models that AUROC or average precision would deploy on Marconi100, against the same warnings on random scored nodes.
usage: ab6_auroc_replay.py OCC_DIR CHOICES.csv OUT.csv REPLAYS SEED"""
import sys; sys.path.insert(0, '/mnt/project-files/paper2/code'); ARG = sys.argv[1:]; sys.argv = ['ab5_replay.py', f'm100_seed{ARG[4]}', ARG[0], '/tmp/work/rep/dbg', '1', 'free']
s = open('/mnt/project-files/paper2/code/ab5_replay.py').read(); s = s[:s.index("    for f in range(153, 159):\n        for b in B: c = {s: hist")]; exec(s)       # loads the occupancy, the scored slots and the losses of one training run
R = int(ARG[3]); P = pd.read_csv(ARG[1]); P = P[(P.scope == 'any node of the job') & (P.seed == int(ARG[4]))]; o = []
for r in P.itertuples():
    x = A[(A['set'] == r.pick) & (A.budget == r.budget) & (A.fold == r.fold) & (A.part == 't')]
    if not len(x): continue
    E.losses(L[L.block == r.fold], IVF[r.fold]); E.events(pd.DataFrame(dict(unit=[], S=[])), 90, 15); bc = code(x); w = E.run(x.t.values, x.unit.values, bc, pool(bc), 1, 0, 0).iloc[0]; q = E.run(x.t.values, x.unit.values, bc, pool(bc), R, 7, 1)
    o.append(dict(standard=r.standard, seed=r.seed, fold=r.fold, budget=r.budget, pick=r.pick, alerts=len(x), hits=w.hits, random_hits=q.hits.mean(), saved=w.saved, random_saved=q.saved.mean(), random_q95=q.saved.quantile(.95), spent=w.spent, random_spent=q.spent.mean(), p_saved=(1 + (q.saved >= w.saved - 1e-9).sum()) / (R + 1)))
O = pd.DataFrame(o); O.to_csv(ARG[2], index=False); print(O.groupby('standard')[['hits', 'random_hits', 'saved', 'random_saved', 'spent', 'random_spent']].sum().round(1).to_string(), '| choices', len(O), 'saved more than 95% of the random ones', int((O.p_saved < .05).sum()))
