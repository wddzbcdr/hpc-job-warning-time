"""Addendum AH, step 1: the released GRAAFE rack model (gitlab.com/ecs-lab/GRAAFE, Apache 2.0) on every rack of Marconi100.

For each rack: fetch the archive of the 15-minute release, score all slots from block 152 on with
  G24  the 49 networks that the authors released (target: an anomaly in the next 6 hours), scaled as in their GNN.py,
  G6   the same network trained again with their settings (target: the next 1.5 hours) at four dates, using nothing later than
       the date: before blocks 152, 153, 155 and 156 (nodes of a graph aligned by time, labels by real time, scaling from the
       training period and clipped, nodes without data masked),
and delete the download.  The network is written in numpy: three graph convolutions on the line graph of the rack (300, 100, 16),
two dense layers, SGD 0.01, 16 time steps per batch in time order, at most 30 epochs, stop after two rises of the last batch's loss.
usage: OPENBLAS_NUM_THREADS=1 python3 aq1_graafe.py REPO WORK OUT RACK...     (REPO: clone of GRAAFE; WORK: folder with enough space)
"""
import io, json, os, subprocess, sys, tarfile, time, zipfile

sys.path.insert(0, "/tmp/work/code")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import T, block, nodes as LABELLED, scor, row, t0
from sklearn.metrics import roc_auc_score

CUTS = {f: int(np.flatnonzero(block == f)[0]) for f in (152, 153, 155, 156)}       # first slot that training must not see
FIRST = CUTS[152]
H = 6                                                                               # 1.5 hours


def fetch(rack, work):
    path = f"{work}/{rack}.tar"
    for k in range(6):
        subprocess.run(["curl", "-sS", "-L", "--retry", "6", "--retry-delay", "8", "-C", "-", "-o", path,
                        f"https://zenodo.org/records/7541722/files/{rack}.tar?download=1"])
        try:
            with tarfile.open(path) as tf:
                tf.getmembers()
            return path
        except Exception as e:
            print(rack, "download again", k, repr(e)[:80], flush=True)
            time.sleep(20)
    raise SystemExit(f"rack {rack}: no download")


def line_graph(n):
    """symmetric normalisation of the adjacency with self-loops, as in GCNConv"""
    a = np.eye(n) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    d = a.sum(1) ** -0.5
    return (d[:, None] * a * d[None]).astype("f4")


class Net:
    def __init__(s, features, rng=None, released=None):
        if released is not None:
            z = zipfile.ZipFile(released)                                           # raw storages only; the pickle is not executed
            get = lambda i, shape: np.frombuffer(z.read(f"archive/data/{i}"), "<f4").reshape(shape).copy()
            s.b1, s.W1 = get(0, 300), get(1, (300, features)).T.copy()
            s.b2, s.W2 = get(2, 100), get(3, (100, 300)).T.copy()
            s.b3, s.W3 = get(4, 16), get(5, (16, 100)).T.copy()
            s.W4, s.b4 = get(6, (16, 16)).T.copy(), get(7, 16)
            s.W5, s.b5 = get(8, (1, 16)).T.copy(), get(9, 1)
            return
        glorot = lambda a, b: rng.uniform(-1, 1, (a, b)).astype("f4") * np.float32((6 / (a + b)) ** 0.5)
        dense = lambda a, b: (rng.uniform(-1, 1, (a, b)).astype("f4") * np.float32(a ** -0.5), rng.uniform(-1, 1, b).astype("f4") * np.float32(a ** -0.5))
        s.W1, s.b1 = glorot(features, 300), np.zeros(300, "f4")
        s.W2, s.b2 = glorot(300, 100), np.zeros(100, "f4")
        s.W3, s.b3 = glorot(100, 16), np.zeros(16, "f4")
        s.W4, s.b4 = dense(16, 16)
        s.W5, s.b5 = dense(16, 1)

    def forward(s, x, A, keep=False):
        """x: time steps x nodes x features; returns the logit of every node"""
        h1 = np.maximum(np.matmul(A, x @ s.W1) + s.b1, 0)
        h2 = np.maximum(np.matmul(A, h1 @ s.W2) + s.b2, 0)
        h3 = np.maximum(np.matmul(A, h2 @ s.W3) + s.b3, 0)
        h4 = h3 @ s.W4 + s.b4
        out = (h4 @ s.W5 + s.b5)[..., 0]
        return (out, (x, h1, h2, h3, h4)) if keep else out

    def step(s, x, y, m, A, lr=0.01, update=True):
        out, (x, h1, h2, h3, h4) = s.forward(x, A, True)
        n = m.sum()
        loss = float((np.maximum(out, 0) - out * y + np.log1p(np.exp(-np.abs(out))))[m].sum() / n)
        g = ((1 / (1 + np.exp(-np.clip(out, -60, 60))) - y) * m / n).astype("f4")[..., None]
        flat = lambda a: a.reshape(-1, a.shape[-1])
        G = {}
        G["W5"], G["b5"] = flat(h4).T @ flat(g), g.sum((0, 1))
        d4 = g @ s.W5.T
        G["W4"], G["b4"] = flat(h3).T @ flat(d4), d4.sum((0, 1))
        d3 = (d4 @ s.W4.T) * (h3 > 0)
        z3 = np.matmul(A.T, d3)
        G["W3"], G["b3"] = flat(h2).T @ flat(z3), d3.sum((0, 1))
        d2 = (z3 @ s.W3.T) * (h2 > 0)
        z2 = np.matmul(A.T, d2)
        G["W2"], G["b2"] = flat(h1).T @ flat(z2), d2.sum((0, 1))
        d1 = (z2 @ s.W2.T) * (h1 > 0)
        z1 = np.matmul(A.T, d1)
        G["W1"], G["b1"] = flat(x).T @ flat(z1), d1.sum((0, 1))
        if not update:
            return loss, G
        for k, v in G.items():
            getattr(s, k)[...] -= np.float32(lr) * v
        return loss


def read(path):
    """per node, in the order of the archive: id, slots, rows with a value for every sensor (scaled to the node's own range, half precision), minimum, width, state, columns;
    and the columns of all nodes in the order of appearance.  A node without a complete row gives its columns and nothing else, as in the released code (two nodes of rack 3)"""
    out, seen = [], {}
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".parquet"):
                continue
            d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas().dropna().sort_values("timestamp")
            c = [c for c in d.columns if c != "timestamp"]
            seen.update(dict.fromkeys(c))
            if not len(d):
                continue
            d["value"] = (d["value"].astype(float) > 0).astype("f4")                   # states 2 and 3 count as 1, as in the released code
            k = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values // 900 - t0
            ok = (k >= 0) & (k < T)
            x = d[c].values.astype("f4")[ok]
            lo = x.min(0)
            w = np.where(x.max(0) > lo, x.max(0) - lo, 1).astype("f4")
            out.append((int(m.name.split("/")[-1][:-8]), k[ok], ((x - lo) / w).astype("f2"), lo, w, x[:, c.index("value")] > 0, c))
    return out, list(seen)


def rows_ahead(v, h):
    """label of the released code: an anomaly in the next h rows"""
    c, i = np.r_[0, np.cumsum(v > 0)], np.arange(len(v))
    return c[np.minimum(i + 1 + h, len(v))] - c[np.minimum(i + 1, len(v))] > 0


def main(repo, work, out, racks):
    want = pd.read_parquet("/tmp/work/b8_want.parquet")
    for rack in racks:
        target = f"{out}/{rack}.npz"
        try:
            os.close(os.open(f"{out}/{rack}.lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        a = time.time()
        path = fetch(rack, work)
        b = time.time()
        R, seen = read(path)                                                            # seen: order of appearance, the archive in its own order
        os.remove(path)
        # nodes have different processor cores; the released code joins the columns and writes 0 where a node lacks one
        names = sorted(seen)                                                            # order of their online program
        R.sort(key=lambda r: r[0])
        F, n = len(names), len(R)
        at = [np.array([names.index(c) for c in r[6]]) for r in R]
        LO, HI = np.zeros((n, F), "f4"), np.zeros((n, F), "f4")
        for i, r in enumerate(R):
            LO[i, at[i]], HI[i, at[i]] = r[3], r[3] + np.where(r[2].max(0) > 0, r[4], 0)
        lo, hi = LO.min(0), HI.max(0)
        width = np.where(hi > lo, hi - lo, 1).astype("f4")

        def scaled(i, j):
            """rows j of node i as MinMaxScaler over all rows of the rack gives them"""
            x = np.zeros((len(R[i][2][j]), F), "f4")
            x[:, at[i]] = R[i][2][j].astype("f4") * R[i][4] + R[i][3]
            return (x - lo) / width

        A = line_graph(n)
        info = dict(rack=int(rack), nodes=n, features=F, rows=int(sum(len(r[1]) for r in R)))

        # G24 as the authors score it: last 20% of the rows, graphs by row number, all rows of the period in the scaler
        # The file of rack 31 is a copy of that of rack 13 (aq6_released_files.py) and does not fit the columns of its rack: no released scores there
        released = f"{repo}/Online/models/24/{rack}_24.pth"
        fits = len(zipfile.ZipFile(released).read("archive/data/1")) == 4 * 300 * F
        net = Net(F, released=released) if fits else None
        order = {"sorted": np.arange(F), "seen": np.array([names.index(c) for c in seen])}   # the order that the released weights expect is not documented
        first = [int(len(r[1]) * 0.8) for r in R]
        size = min(len(r[1]) - i for r, i in zip(R, first))
        s = {k: [] for k in order}
        for j in range(0, size if fits else 0, 512):
            x = np.stack([scaled(i, np.arange(first[i] + j, first[i] + min(j + 512, size))) for i in range(n)], 1)
            for k, o in order.items():
                s[k].append(net.forward(x[..., o], A))
        y = np.stack([rows_ahead(r[5], 24)[i:i + size] for r, i in zip(R, first)], 1).ravel()
        cur = np.stack([r[5][i:i + size] for r, i in zip(R, first)], 1).ravel()
        auc = lambda y, s: round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None
        keep = np.r_[True, ~y[:-1]]                                                  # the filter of their roc_avg.py
        for k in order:
            if fits:
                z = np.concatenate(s[k]).ravel()
            info[f"g24_{k}"] = dict(theirs=auc(y[keep], z[keep]), all=auc(y, z), normal=auc(y[~cur], z[~cur])) if fits else dict(theirs=None, all=None, normal=None)
        info.update(state=dict(theirs=auc(y[keep], cur[keep]), all=auc(y, cur)), train_end=int(max(r[1][i - 1] for r, i in zip(R, first))))

        # one array on the time grid, scaled to the full range of the rack
        X, has, bad = np.zeros((T, n, F), "f2"), np.zeros((T, n), bool), np.zeros((T, n), bool)
        ids = [r[0] for r in R]
        for i in range(n):
            k = R[i][1]
            X[k, i], has[k, i], bad[k, i] = scaled(i, slice(None)), True, R[i][5]
            R[i] = None
        c = np.vstack([np.zeros((1, n)), np.cumsum(bad, 0)])
        i = np.arange(T)
        ahead = c[np.minimum(i + 1 + H, T)] - c[np.minimum(i + 1, T)] > 0            # an anomaly in the next 1.5 hours
        P = np.full((6, T - FIRST, n), np.nan, "f4")                                  # G24 in both orders, G6 by date of training
        for q, o in enumerate(order.values() if fits else ()):
            P[q] = np.concatenate([net.forward(X[j:j + 512].astype("f4")[..., o], A) for j in range(FIRST, T, 512)])
        for q, (f, cut) in enumerate(CUTS.items(), 2):
            there = [i for i in range(n) if has[:cut, i].any()]
            l = np.min([X[:cut, i][has[:cut, i]].min(0) for i in there], 0).astype("f4")
            u = np.max([X[:cut, i][has[:cut, i]].max(0) for i in there], 0).astype("f4")
            w = np.where(u > l, u - l, 1).astype("f4")
            steps = np.flatnonzero(has[:cut - H].any(1))                             # the labels end before the date
            net, last, rises = Net(F, np.random.default_rng(1000 * f + int(rack))), 100.0, 0
            for epoch in range(30):
                for j in range(0, len(steps), 16):
                    b_ = steps[j:j + 16]
                    x = np.clip((X[b_].astype("f4") - l) / w, 0, 1) * has[b_][..., None]
                    loss = net.step(x, ahead[b_].astype("f4"), has[b_], A)
                if loss > last:
                    rises += 1
                    if rises >= 2:
                        break
                else:
                    rises = 0
                last = loss
            P[q] = np.concatenate([net.forward(np.clip((X[j:j + 512].astype("f4") - l) / w, 0, 1) * has[j:j + 512][..., None], A) for j in range(FIRST, T, 512)])
            late = slice(cut, T)
            m = has[late]
            yy, ss, nn = ahead[late][m], P[q][cut - FIRST:][m], ~bad[late][m]
            info[f"g6_{f}"] = dict(epochs=epoch + 1, loss=round(loss, 4), auc_all=auc(yy, ss), auc_normal=auc(yy[nn], ss[nn]), state=auc(yy, ~nn))
        P[:, ~has[FIRST:]] = np.nan

        # keep the slots on which a warning can be raised and the rows that the time curves need
        N, S, Q = [], [], []
        w = want[want.n.isin(ids)]
        for i, node in enumerate(ids):
            use = np.zeros(T, bool)
            if row[node] >= 0:
                use |= scor[row[node]]
            use[w.t[w.n == node].values] = True
            t = np.flatnonzero(use)
            t = t[t >= FIRST]
            N.append(np.full(len(t), node, "i2")); S.append(t.astype("i4")); Q.append(P[:, t - FIRST, i].T)
        np.savez(target + ".tmp.npz", n=np.concatenate(N), t=np.concatenate(S), P=np.concatenate(Q))
        os.replace(target + ".tmp.npz", target)
        info.update(download=round(b - a), seconds=round(time.time() - b))
        with open(f"{out}/info.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":                                                       # numeric check of the gradient
        r = np.random.default_rng(0)
        net, A = Net(9, r), line_graph(5)
        for k in ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4", "W5", "b5"):
            setattr(net, k, getattr(net, k).astype("f8"))
        A = A.astype("f8")
        x, y, m = r.random((3, 5, 9)), (r.random((3, 5)) < 0.4).astype("f8"), r.random((3, 5)) < 0.8
        _, G = net.step(x, y, m, A, update=False)
        for k in G:
            p = getattr(net, k)
            i = tuple(r.integers(0, d) for d in p.shape)
            old, e = p[i], 1e-6
            p[i] = old + e; up, _ = net.step(x, y, m, A, update=False)
            p[i] = old - e; down, _ = net.step(x, y, m, A, update=False)
            p[i] = old
            print(k, i, float(G[k][i]), (up - down) / (2 * e))
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
