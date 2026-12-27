"""Addendum X, shared parts: raw Ganglia readings of Marconi100 on a grid of one value per node and minute."""
import io, json, sys, time, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, requests
from concurrent.futures import ThreadPoolExecutor
TOTAL, SWAP = 329871872., 4194240.                                   # kB, constants of the nodes
MET = ['mem_free', 'mem_cached', 'swap_free', 'load_one', 'cpu_idle', 'cpu_wio', 'cpu_system', 'proc_total', 'bytes_in']
SER = ['avail', 'swap', 'load', 'idle', 'wio', 'system', 'procs', 'net']
MONTHS = [f'{y}-{m:02d}' for y in (20, 21, 22) for m in range(1, 13) if (20, 5) <= (y, m) <= (22, 9)]
REC = {l.split(':')[1].strip(): l.split(':')[0].strip() for l in open('/tmp/work/months.txt') if ':' in l}
UN = np.load('/tmp/pkg/repo/results/cache_main.npz')['nodes'].astype(int); N = len(UN); CHUNK = 24 << 20


def piece(rec, month, a, b):
    for i in range(15):
        try:
            r = requests.get(f'https://zenodo.org/api/records/{rec}/files/{month}.tar/content', headers={'Range': f'bytes={a}-{b}'}, timeout=180)
            if r.status_code == 429: time.sleep(min(65, int(r.headers.get('retry-after', '20')) + 1)); continue
            assert r.status_code == 206 and len(r.content) == b - a + 1, r.status_code
            if int(r.headers.get('x-ratelimit-remaining', '99')) < 15: time.sleep(5)
            return r.content
        except Exception as e:
            print('retry', month, repr(e)[:90], flush=True); time.sleep(3 * (i + 1))
    raise IOError('range failed')


def member(month, metric):
    return next(e for e in map(json.loads, open(f'/tmp/work/ls/{month}.jsonl')) if f'plugin=ganglia_pub/metric={metric}/' in e['name'] and e['size'])


def submit(pool, month, metric):
    e = member(month, metric); a, n = e['data'], e['size']
    return [pool.submit(piece, REC[month], month, a + k, a + min(k + CHUNK, n) - 1) for k in range(0, n, CHUNK)]


def edge(month, k=0):
    """first minute of the month (local midnight, as the monthly files are cut), k months later"""
    return int((pd.Timestamp('20' + month + '-01', tz='Europe/Rome') + pd.DateOffset(months=k)).tz_convert('UTC').timestamp() // 60)


def grid(raw, g0, width):
    """one value per node and minute, gaps filled for at most three minutes"""
    t = pq.read_table(io.BytesIO(raw), read_dictionary=['node']); G = np.full(N * width, np.nan, 'f4'); look = pd.Series(np.arange(N), index=UN.astype(str))
    for b in t.to_batches():
        d = b.column(b.schema.get_field_index('node')); u = look.reindex(d.dictionary.to_pylist()).values[d.indices.to_numpy(zero_copy_only=False)]
        m = b.column(b.schema.get_field_index('timestamp')).cast(pa.int64()).to_numpy(zero_copy_only=False) // 60000 - g0; v = b.column(b.schema.get_field_index('value')).to_numpy(zero_copy_only=False)
        ok = np.isfinite(u) & (m >= 0) & (m < width); G[u[ok].astype('i8') * width + m[ok]] = v[ok]
    return G.reshape(N, width)


def fill(G):
    for _ in range(3): G[:, 1:] = np.where(np.isnan(G[:, 1:]), G[:, :-1], G[:, 1:])
    return G
