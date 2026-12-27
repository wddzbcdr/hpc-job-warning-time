"""Addendum Y2: does any input of the learned models change when the future changes?

Everything that happens after a moment t is replaced by random values: hardware messages, jobs that start later, the ends and outcomes of
running jobs, later usage samples. The inputs of all units with a job up to t are computed by the unchanged code of the main analysis and must
be identical. Three moments in the later period for every system.
The published Marconi100 predictors passed the same test in the first paper (scripts/test_no_future.py of its repository).
usage: ae1_no_future.py mira|theta|stampede WORK_DIR"""
import contextlib
import gc
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
system, work = sys.argv[1], sys.argv[2].rstrip("/") + "/"
os.makedirs(work, exist_ok=True)
rng = np.random.default_rng(0)


def run(text, args):
    """execute part of a script and return its names"""
    space = {"__name__": "part"}
    sys.argv = args
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(text, args[0], "exec"), space)
    return space


def free(space):
    """the functions of a script refer to its names, so the arrays would stay in memory"""
    space.clear()
    gc.collect()


def same(a, b):
    return np.array_equal(np.nan_to_num(np.asarray(a, "f8"), nan=-9.87e30), np.nan_to_num(np.asarray(b, "f8"), nan=-9.87e30))


if system in ("mira", "theta"):
    src = (HERE / "l1c_learn.py").read_text()
    src = src[:src.index("# rows: positives are busy")].replace("P=f'/tmp/work/learn/{SYS}_'", "P=PLACE")
    assert "P=PLACE" in src
    os.makedirs(work + "x", exist_ok=True)
    base = dict(np.load(f"/tmp/work/learn/{system}_in.npz"))
    for name in ("a_", "b_"):
        link = Path(work + "x/" + name + "losses.parquet")
        if not link.exists():
            link.symlink_to(f"/tmp/work/learn/{system}_losses.parquet")
    a = Path(work + "x/a_in.npz")
    if not a.exists():
        a.symlink_to(f"/tmp/work/learn/{system}_in.npz")
    H, NU = int(base["H"]), int(base["NU"])
    cuts = np.sort(rng.integers(int(.75 * H), int(.98 * H), 3))
    g = run(src.replace("P=PLACE", f"P={work + 'x/a_'!r}"), ["l1c_learn.py", system, "1"])
    first = [g["chunk"](c - 100, c + 1) for c in cuts]
    names = g["COL"]
    after = [g["chunk"](c + 2, c + 60) for c in cuts]
    free(g)
    for c, (h, u, X), (h2, u2, X2) in zip(cuts, first, after):
        z = {k: v.copy() for k, v in base.items()}
        late = z["eh"] >= c                                   # events of the hour that begins at c and later
        n = int(late.sum())
        z["u"][late], z["m"][late], z["f"][late] = rng.integers(0, NU, n), rng.integers(0, len(z["names"]), n), rng.random(n) < .3
        busy = z["jat"][c + 1:]
        z["jat"][c + 1:] = rng.integers(-1, len(z["ja"]), busy.shape)
        z["st"][c:] = rng.integers(0, 5, z["st"][c:].shape)
        new = z["ja"] > c * 3600
        z["jw"][new], z["jn"][new] = rng.random(new.sum()) * 1e5, rng.integers(1, 5000, new.sum())
        z["je"] = rng.random(len(z["je"])) * H * 3600         # the ends of all jobs
        np.savez(work + "x/b_in.npz", **z)
        g = run(src.replace("P=PLACE", f"P={work + 'x/b_'!r}"), ["l1c_learn.py", system, "1"])
        h1, u1, X1 = g["chunk"](c - 100, c + 1)
        h3, u3, X3 = g["chunk"](c + 2, c + 60)
        free(g)
        ok = np.array_equal(h, h1) and np.array_equal(u, u1) and same(X, X1)
        changed = [names[i] for i in range(X.shape[1]) if len(X3) and not (len(X2) == len(X3) and same(X2[:, i], X3[:, i]))]
        print(system, "hour", c, "rows up to the cut", len(h), "inputs", X.shape[1], "identical", ok, "| inputs that differ after the cut", len(changed), flush=True)
        assert ok and len(changed) == X.shape[1]
else:
    # step 1: from the raw samples to usage values; one month, everything after a cut replaced
    src = (HERE / "m0_features.py").read_text()
    src = src[:src.index("for m in months[PART::PARTS]:")]
    old = "raw=subprocess.run(['curl','-sSL','--retry','4','-m','600',URL+m+'.zip'],capture_output=True,check=True).stdout"
    assert src.count(old) == 1 and src.count("h,j,t=d.host.values") == 1
    month = "2016-12"
    f = work + month + ".zip"
    head = run(src, ["m0_features.py", "0", "1"])
    if not os.path.exists(f):
        import subprocess
        subprocess.run(["curl", "-sSL", "--retry", "4", "-m", "600", head["URL"] + month + ".zip", "-o", f], check=True)
    src = src.replace(old, f"raw=open({f!r},'rb').read()").replace("h,j,t=d.host.values", "d=HOOK(d); h,j,t=d.host.values", 1)
    got = {}
    for name in ("a", "b"):
        g = run(src, ["m0_features.py", "0", "1"])
        g["OUT"] = work + name + "_"

        def hook(d, name=name):
            if name == "a":
                return d
            d = d.copy()
            late = (d.t >= got["cut"]).values
            for k in ("cpu", "memc", "mem", "nfs", "blk"):
                v = rng.random(late.sum()) * 50
                v[rng.random(len(v)) < .2] = np.nan
                d.loc[late, k] = v.astype(d[k].dtype)
            return d
        g["HOOK"] = hook
        p = work + name + "_" + month + ".parquet"
        if os.path.exists(p):
            os.remove(p)
        g["month"](month)
        got[name] = pd.read_parquet(p)
        if name == "a":
            t = np.sort(got["a"].t.unique())
            got["cut"] = int(t[int(.6 * len(t))] // 600 * 600)          # start of a 10-minute slot
    a, b = [got[k][got[k].t < got["cut"]].reset_index(drop=True) for k in ("a", "b")]
    c, d = [got[k][got[k].t >= got["cut"]].reset_index(drop=True) for k in ("a", "b")]
    ok = len(a) == len(b) and all(same(a[k], b[k]) for k in a)
    print("stampede samples of", month, "rows before the cut", len(a), "values", a.shape[1] - 3, "identical", ok, "| values that differ after it",
          sum(not same(c[k], d[k]) for k in c if k not in ("t", "host", "jid")), flush=True)
    assert ok
    # step 2: from usage values and the job table to the inputs of the model
    src = (HERE / "m1_learn.py").read_text()
    src = src[:src.index("if MODE=='rows':")].replace("O=P+'m/'", f"O={work + 'm/'!r}")
    real = pd.read_parquet
    first = run(src, ["m1_learn.py", "rows", "0", "1"])
    for m in ("2016-09", "2017-03", "2017-10"):
        file = f"/tmp/work/fresco/feat/{m}.parquet"
        r, t, X = first["rows"](file)
        cut = float(np.quantile(t, .5))

        def changed(path, columns=None, **k):
            d = real(path, columns=columns, **k)
            if str(path).endswith("S_all.parquet"):
                # sample times are rounded down to the full minute, job times are in seconds: in September 2016, 2.7% of the samples carry a time up to 58 seconds
                # before the recorded begin of their own job, which already runs then. So a job counts as later if it begins after that minute.
                run_on, new = (d.e > cut).values, (d.a >= cut + 60).values
                d.loc[run_on, "e"] = (cut + 1 + rng.random(run_on.sum()) * 3e6).astype(d.e.dtype)
                d.loc[run_on, "st"] = np.where(rng.random(run_on.sum()) < .3, "NODE_FAIL", "COMPLETED")
                d.loc[new, "lim"] = rng.integers(1, 3000, new.sum()).astype(d.lim.dtype)
                d.loc[new, "nh"] = rng.integers(1, 500, new.sum()).astype(d.nh.dtype)
            return d
        pd.read_parquet = changed
        try:
            g = run(src, ["m1_learn.py", "rows", "0", "1"])
        finally:
            pd.read_parquet = real
        _, t1, X1 = g["rows"](file)
        s = t <= cut
        n = sum(not same(X[~s, i], X1[~s, i]) for i in range(X.shape[1]))
        print("stampede inputs of", m, "rows up to the cut", int(s.sum()), "inputs", X.shape[1], "identical", same(X[s], X1[s]), "| inputs that differ after it", n, flush=True)
        assert same(X[s], X1[s]) and n
        free(g)
print("passed")
