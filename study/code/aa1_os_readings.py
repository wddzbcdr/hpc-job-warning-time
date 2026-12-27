"""Addendum X, step 1: raw system readings of Marconi100, one value per node and minute. For every month: warnings of the fixed rules on all nodes,
the readings before every loss and before the pretended loss of its matched jobs, and the rank of the failing node among busy nodes. usage: aa1_os_readings.py OUT_DIR [months]"""
import sys, os; sys.path.insert(0, '/mnt/project-files/paper2/code'); from aa_common import *
O = sys.argv[1]; os.makedirs(O, exist_ok=True); HEAD, T = 1560, time.time(); say = lambda *x: print(*x, round(time.time() - T), flush=True)
RULES = {**{f'avail<{q}': ('avail', '<', q, 3) for q in (.558, .271, .228, .10, .05, .02, .01)}, **{f'swap>{q}': ('swap', '>', q, 3) for q in (.1, .5, .9)}, **{f'load>{q}': ('load', '>', q, 3) for q in (128, 192, 256, 512)},
         **{f'wio>{q}': ('wio', '>', q, 3) for q in (10, 25, 50)}, **{f'system>{q}': ('system', '>', q, 3) for q in (25, 50, 75)}}


def held(c, k):
    """condition true for the last k minutes"""
    s = np.cumsum(np.pad(c.astype('i4'), ((0, 0), (k, 0))), 1); return s[:, k:] - s[:, :-k] == k


def before(G, k, gap):
    """mean of the k minutes that end gap minutes ago"""
    v = np.isfinite(G); s = np.cumsum(np.pad(np.where(v, G, 0).astype('f8'), ((0, 0), (k + gap, 0))), 1); n = np.cumsum(np.pad(v.astype('i4'), ((0, 0), (k + gap, 0))), 1); w = G.shape[1]
    S, C = s[:, k:k + w] - s[:, :w], n[:, k:k + w] - n[:, :w]; return np.where(C >= k // 2, S / np.maximum(C, 1), np.nan)


def alarms(H):
    """rising edges, then 60 silent minutes per node"""
    H = H.copy(); H[:, 1:] &= ~held(np.where(H, True, False), 1)[:, :-1]; u, m = np.nonzero(H); keep = []; lu = lm = -10**9
    for a, b in zip(u, m):
        if a != lu or b - lm >= 60: keep.append((a, b)); lu, lm = a, b
    return np.array(keep, 'i8').reshape(-1, 2)


from settings import read
A = pd.read_parquet('/tmp/work/when_m100/m_pairs.parquet'); L = read('marconi100_losses').assign(S=lambda d: d.S_node); L = L[L.S.notna()].reset_index(drop=True); J = read('marconi100_job_rows').sort_values('a').reset_index(drop=True)
rome = lambda s: pd.to_datetime(s, unit='s', utc=True).dt.tz_convert('Europe/Rome').dt.strftime('%y-%m'); A['mon'], L['mon'] = rome(A.S), rome(L.S); todo = sys.argv[2:] or MONTHS; pool = ThreadPoolExecutor(14); tail = None; wait = {}
for i, m in enumerate(todo):
    for k in todo[i:i + 2]:
        if k not in wait and not os.path.exists(f'{O}/{k}.done'): wait[k] = {x: submit(pool, k, x) for x in MET}
    if os.path.exists(f'{O}/{m}.done'): tail = None; continue
    g0, w = edge(m) - HEAD, edge(m, 1) - edge(m) + HEAD; R = {}; f = wait.pop(m); mb = 0
    for x in MET:
        raw = b''.join(p.result() for p in f.pop(x)); mb += len(raw) / 1e6; G = grid(raw, g0, w); del raw
        if tail is not None and tail[0] == g0: G[:, :HEAD] = np.where(np.isnan(G[:, :HEAD]), tail[1][x], G[:, :HEAD])
        R[x] = fill(G)
    say(m, 'read', round(mb), 'MB'); tail = (edge(m, 1) - HEAD, {x: R[x][:, -HEAD:].copy() for x in MET})
    X = dict(avail=(R['mem_free'] + R['mem_cached']) / TOTAL, swap=1 - R['swap_free'] / SWAP, load=R['load_one'], idle=R['cpu_idle'], wio=R['cpu_wio'], system=R['cpu_system'], procs=R['proc_total'], net=R['bytes_in']); del R; out = []
    with np.errstate(invalid='ignore'):
        C = {n: held((X[s] < q) if o == '<' else (X[s] > q), k) for n, (s, o, q, k) in RULES.items()}
        C['stall'] = held(X['idle'] > 99, 10) & (before(X['idle'], 60, 10) < 90); C['net off'] = held(X['net'] < 1000, 10) & (before(X['net'], 60, 10) > 10000); C['procs x1.5'] = held(X['procs'] > 1.5 * before(X['procs'], 60, 3), 3)
        for n, c in C.items():
            q = alarms(c); q = q[q[:, 1] >= HEAD]; out.append(pd.DataFrame(dict(rule=n, unit=q[:, 0], t=(q[:, 1] + g0 + 1) * 60.)))
    del C; al = pd.concat(out); al.to_parquet(f'{O}/{m}_alarms.parquet', index=False); cover = np.isfinite(X['avail'][:, HEAD:]).mean()
    P = A[A.mon == m]; s = (P.S.values // 60 - g0).astype(int); a = (P.a.values // 60 - g0).astype(int) + 1; D = np.full((len(P), 8, 209), np.nan, 'f2')
    for j, n in enumerate(SER):
        G = X[n]; z = dict(load=1 / 128, idle=.01, wio=.01, system=.01, procs=1e-3).get(n, 1)
        for r, (u, si, ai) in enumerate(zip(P.unit.values, s, a)):
            v = G[u, max(si - 1440, 0):si + 1].astype('f8'); v = np.r_[np.full(1441 - len(v), np.nan), v]; v[:max(0, 1440 - (si - ai))] = np.nan; v = np.log10(1 + np.maximum(v, 0)) if n == 'net' else v * z
            q = v[:1320].reshape(88, 15); c = np.isfinite(q); D[r, j, :88] = np.where(c.sum(1) >= 5, np.where(c, q, 0).sum(1) / np.maximum(c.sum(1), 1), np.nan); D[r, j, 88:] = v[1320:]
    np.savez(f'{O}/{m}_win.npz', pid=P.pid.values, D=D); Q = L[L.mon == m]; jj = J[(J.e > g0 * 60) & (J.a < (g0 + w) * 60)]; rank = []
    for r in Q.itertuples():
        for lead in (2, 5, 10, 15, 30, 45, 60, 75, 90, 360, 720):
            t = r.S - 60 * lead; k = int(t // 60 - g0)
            if t < r.a + 60 or k < 0: continue
            b = np.unique(jj.unit.values[(jj.a.values <= t) & (jj.e.values > t)]); b = b[b != r.unit]; row = dict(id=r.Index, inc=r.inc, lead=lead)
            for n in SER:
                v, o = X[n][r.unit, k], X[n][b, k]; o = o[np.isfinite(o)]; row[n] = v; row['r_' + n] = ((o < v).mean() + (o <= v).mean()) / 2 if np.isfinite(v) and len(o) else np.nan
            rank.append(row)
    pd.DataFrame(rank).to_parquet(f'{O}/{m}_rank.parquet'); json.dump(dict(cover=float(cover), mb=mb), open(f'{O}/{m}.done', 'w')); say(m, 'coverage', round(float(cover), 3), 'alarms', len(al), 'pairs', len(P), 'losses', len(Q)); del X, D
