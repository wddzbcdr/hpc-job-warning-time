"""Addendum Y4: the whole selection repeated with warnings on random units.
Every candidate keeps its times and the number of warnings at each time. The units are drawn from those that the candidate could have warned about at that time
(models: units with a job that were scored then; hardware rules: all units), never a unit that had a random warning of the same candidate in the 60 minutes before.
mode "free": units drawn one by one. mode "rack": warnings of one rack at one time stay together in one random rack.
This file holds the engine; ab5_replay.py runs it."""
import sys, numpy as np, pandas as pd; from numba import njit; from scipy.stats import chi2, poisson
sys.path[:0] = ['/mnt/project-files/paper2/toolkit', '/mnt/project-files/paper2/toolkit/examples']; import jobclock as jc, systems


@njit(cache=True)
def latest_end(ptr, rj, e):
    o = np.empty(len(rj))
    for h in range(len(ptr) - 1):
        m = -1e18
        for i in range(ptr[h], ptr[h + 1]):
            m = max(m, e[rj[i]]); o[i] = m
    return o


@njit
def draw(EU, x0, x1, last, t):
    """a random unit of EU[x0:x1] without a warning in the last hour"""
    v = -1
    for _ in range(300):
        v = EU[x0 + np.random.randint(x1 - x0)]
        if t >= last[v] + 3600: break
    return v


@njit
def play(R, seed, mode, t, u0, bt, e0, e1, EU, rack, ru, holder, ptr, rj, latest, a, e, nodes, ck, S, kept, inc, K, use, early, late, evp, evt, ev_early, ev_late):
    """mode 0: the real units, 1: free, 2: rack. Warnings sorted by batch and rack; bt: first warning of every batch; EU[e0:e1]: units that could be warned about, sorted.
    Returns per replay: incidents hit, jobs hit, events hit, checkpoints, their node-hours, node-hours saved, sum of squares of the savings per incident"""
    np.random.seed(seed); n = len(t); H, J, EV, NC = np.zeros(R, np.int64), np.zeros(R, np.int64), np.zeros(R, np.int64), np.zeros(R, np.int64); C, Y, Q = np.zeros(R), np.zeros(R), np.zeros(R)
    ih, jh, eh = np.full(K, -1), np.full(len(S), -1), np.full(len(evt), -1); stamp, until, best = np.full(len(S), -1), np.empty(len(S)), np.empty(len(S)); gain, last, pick, lost = np.empty(K), np.empty(len(holder)), np.empty(n, np.int64), np.empty(n * 4 + 1, np.int64)
    for r in range(R):
        last[:] = -1e18; gain[:] = 0.; nl = 0
        for b in range(len(bt) - 1):
            i0, i1, x0, x1 = bt[b], bt[b + 1], e0[b], e1[b]
            if mode == 0:
                for i in range(i0, i1): pick[i] = u0[i]
            elif mode == 1:
                for i in range(i0, i1): pick[i] = draw(EU, x0, x1, last, t[i]); last[pick[i]] = t[i]
            else:
                i = i0
                while i < i1:
                    j = i
                    while j < i1 and rack[u0[j]] == rack[u0[i]]: j += 1
                    lo, hi = x0, x1
                    for _ in range(60):                                       # a rack with enough free units
                        g = rack[EU[x0 + np.random.randint(x1 - x0)]]; lo = x0 + np.searchsorted(EU[x0:x1], ru[g]); hi = x0 + np.searchsorted(EU[x0:x1], ru[g + 1]); free = 0
                        for w in range(lo, hi): free += t[i] >= last[EU[w]] + 3600
                        if free >= j - i: break
                        lo, hi = x0, x1
                    for k in range(i, j): pick[k] = draw(EU, lo, hi, last, t[k]); last[pick[k]] = t[k]
                    i = j
        for i in range(n):
            v, x = pick[i], t[i]; k = evp[v] + np.searchsorted(evt[evp[v]:evp[v + 1]], x + ev_late)
            while k < evp[v + 1] and evt[k] <= x + ev_early:
                if eh[k] != r: eh[k] = r; EV[r] += 1
                k += 1
            h = holder[v]; lo, hi = ptr[h], ptr[h + 1]
            while lo < hi:
                m = (lo + hi) // 2
                if a[rj[m]] <= x: lo = m + 1
                else: hi = m
            k = lo - 1
            while k >= ptr[h] and latest[k] > x:                              # every job that runs on the unit
                q = rj[k]; k -= 1
                if e[q] <= x: continue
                dead = S[q] == S[q]
                if dead and use[q] and S[q] - late > max(S[q] - early, a[q]) and max(S[q] - early, a[q]) <= x <= S[q] - late:
                    if ih[inc[q]] != r: ih[inc[q]] = r; H[r] += 1
                    if jh[q] != r: jh[q] = r; J[r] += 1
                if stamp[q] != r:
                    stamp[q] = r; until[q] = -1e18; best[q] = -1.
                    if dead: lost[nl] = q; nl += 1
                if x >= until[q]:
                    until[q] = x + 3600; NC[r] += 1; C[r] += ck[q] / 3600 * nodes[q]
                    if dead and x > a[q] and x + ck[q] <= S[q]: best[q] = max(best[q], x)
        for k in range(nl):
            q = lost[k]
            if best[q] > 0: gain[inc[q]] += nodes[q] * max(best[q] - kept[q], 0.) / 3600
        Y[r] = gain.sum(); Q[r] = (gain ** 2).sum()
    return H, J, EV, NC, C, Y, Q


class Replay:
    def __init__(self, occ, name):
        z = np.load(occ); self.rj, self.ptr, self.a, self.e, self.nodes, self.holder = z['job'], z['ptr'], z['a'].astype('f8'), z['e'].astype('f8'), z['nodes'].astype('f8'), z['holder']; r = np.unique(z['rack'], return_inverse=True)[1]; self.order = np.argsort(r, kind='stable'); self.new = np.argsort(self.order); self.rack, self.holder = r[self.order], self.holder[self.order]      # units renumbered rack by rack
        self.ru = np.searchsorted(self.rack, np.arange(self.rack.max() + 2)); self.latest = latest_end(self.ptr, self.rj, self.e); self.cost = systems.checkpoint(name); self.ck = np.asarray(self.cost(np.maximum(self.nodes, 1)), 'f8') * 60; self.NU = len(self.holder); self.jid = z['jid'] if 'jid' in z.files else None; self.hosts = z['hosts'] if 'hosts' in z.files else None

    def losses(self, d, interval, bill=None):
        """d: losses for test 1 (S, job); bill: losses for test 2 (default: the same). One time per job: the first"""
        S, use, kept, inc = np.full(len(self.a), np.nan), np.zeros(len(self.a), bool), np.zeros(len(self.a)), np.zeros(len(self.a), 'i8')
        for x, f in ((bill if bill is not None else d, False), (d, True)):
            x = x.sort_values('S').drop_duplicates('job'); j = x.job.values.astype(int); S[j] = x.S.values; use[j] = f
        j = np.flatnonzero(S == S); S[j[S[j] <= self.a[j]]] = np.nan; use &= S == S; j = np.flatnonzero(S == S); number = d.sort_values('S').drop_duplicates('job').set_index('job').inc.reindex(j).values if bill is None and 'inc' in d else jc.incidents(S[j], 30.)      # the incidents of the list; two lists: formed again
        inc[j] = np.unique(number, return_inverse=True)[1]; step = interval * 60
        kept[j] = self.a[j] + (np.floor(np.maximum(S[j] - self.ck[j] - self.a[j], 0) / step) * step if np.isfinite(step) else 0); self.L = (S, kept, inc, int(inc.max()) + 1 if len(j) else 1, use)

    def events(self, d, early, late):
        d = d.assign(unit=self.new[d.unit.values.astype(int)]).sort_values(['unit', 'S']); u = d.unit.values; self.E = (np.searchsorted(u, np.arange(self.NU + 1)), d.S.values.astype('f8'), early * 60., late * 60.)

    def run(self, t, u, batch, pool, R, seed, mode):
        """batch: code of the time step of every warning; pool: (EU, first, last) by batch code, EU in the new numbers"""
        u = self.new[np.asarray(u).astype(int)]; o = np.lexsort((t, self.rack[u], batch)); t, u, batch = t[o].astype('f8'), u[o].astype('i8'), batch[o]; c, first = np.unique(batch, return_index=True); bt = np.r_[first, len(t)]
        EU, e0, e1 = (np.arange(self.NU, dtype='i4'), np.zeros(len(c), 'i8'), np.full(len(c), self.NU, 'i8')) if pool is None else (pool[0], pool[1][c], pool[2][c]); assert (e1 > e0).all(); S, kept, inc, K, use = self.L
        r = play(R, seed, mode, t, u, bt, e0.astype('i8'), e1.astype('i8'), EU, self.rack, self.ru, self.holder, self.ptr, self.rj, self.latest, self.a, self.e, self.nodes, self.ck, S, kept, inc, K, use, 90 * 60., 15 * 60., *self.E); return pd.DataFrame(dict(zip(('hits', 'jobs', 'events', 'checkpoints', 'spent', 'saved', 'sq'), r)))


def passes(r, lam, K, lam_ev=None):
    """which standards would accept a candidate, from its replays (table) and the expected numbers of hits"""
    p = np.where(r.hits > 0, poisson.sf(r.hits - 1, lam), 1.); y, q = r.saved.values, np.maximum(r.sq.values, 1e-12); low = np.where(y > 0, q / (2 * np.maximum(y, 1e-9)) * chi2.ppf(.05, 2 * y * y / q), 0.); o = {'jobs': p < .05, 'test 1': p < .05 / K, 'tests 1 and 2': (p < .05 / K) & (low > r.spent.values)}
    if lam_ev is not None: o = {'events': np.where(r.events > 0, poisson.sf(r.events - 1, lam_ev), 1.) < .05, **o}
    return o
