"""The inputs of the learned models of Stampede a second time, from their description in the paper (Appendix "Inputs of the predictors
and when they exist") and from the public monthly archives.

For a sample of rows (a node with a job, every half hour) of one month every input is computed with a plain query and compared with the
value that the first program gave to the models. The sample holds random rows and all rows 15 to 90 minutes before a loss.

usage: second_inputs_stampede.py ROWS.parquet OUT.csv ARCHIVE.zip [ARCHIVE.zip ...]
ARCHIVE: the month of the rows first, then the three months before it (https://www.frescodata.xyz, download-archive?name=2017-06.zip)"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROWS, OUT, archives = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
first, queues = pd.read_parquet(ROWS), json.loads(ROWS.with_suffix(".json").read_text())["queues"]
VALUES = {"value_cpuuser": "cpu", "value_memused_minus_diskcache": "mem", "value_memused": "memc", "value_nfs": "nfs", "value_block": "blk"}


def number(x):
    return pd.to_numeric(x.astype(str).str.replace(r"\D", "", regex=True))


def seconds(x):
    return (pd.to_datetime(x, utc=True).dt.tz_localize(None).dt.floor("s") - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)


samples, fails = [], []
wanted = set(first.jid)
for n, name in enumerate(archives):
    archive = zipfile.ZipFile(name)
    for member in sorted(x for x in archive.namelist() if x.endswith(".parquet") and "_S." in x):
        d = pd.read_parquet(io.BytesIO(archive.read(member)))
        if not len(d):
            continue
        for c in ("jid", "host"):                                              # few different texts, many rows
            d[c] = d[c].astype("category")
            d[c] = number(pd.Series(d[c].cat.categories)).to_numpy()[d[c].cat.codes]
        f = d[d.exitcode.astype(str) == "NODE_FAIL"]
        if len(f):
            f = f.drop_duplicates(["jid", "host"])
            fails.append(pd.DataFrame(dict(jid=f.jid, host=f.host, user=number(f.username), end=seconds(f.end_time))))
        if n == 0:
            d = d[d.jid.isin(wanted)]
            for c in VALUES:
                d[c] = pd.to_numeric(d[c]).astype("f4") if c in d else np.nan
            samples.append(pd.DataFrame(dict(jid=d.jid, host=d.host, t=seconds(d.time), start=seconds(d.start_time), limit=pd.to_numeric(d.timelimit), nodes=pd.to_numeric(d.nhosts),
                                             queue=d.queue.astype(str), user=number(d.username), **{v: d[k] for k, v in VALUES.items()})))
samples = pd.concat(samples).sort_values(["jid", "host", "t"], kind="stable").drop_duplicates(["jid", "host", "t"])
fails = pd.concat(fails).drop_duplicates(["jid", "host"])
fail_jobs = fails.drop_duplicates("jid")
node = {k: g for k, g in samples.groupby(["jid", "host"])}
samples["slot"] = samples.t // 600
slot = {k: g for k, g in samples.groupby(["jid", "slot"])}
print("samples", len(samples), "NODE_FAIL jobs", len(fail_jobs), "on nodes", len(fails))


def inputs(t, host, jid):
    g = node[jid, host]
    g = g[g.t <= t]                                                            # nothing later than the row
    x, back = g.iloc[-1], t - g.t.to_numpy()
    assert x.t == t
    mem, cpu = g.mem.to_numpy(float), g.cpu.to_numpy(float)
    change = lambda k, far: mem[-1] - mem[-1 - k] if len(g) > k and back[-1 - k] <= far else np.nan
    hour = [cpu[-1 - k] for k in range(7) if len(g) > k and (k == 0 or back[-1 - k] <= 600 * k + 300)]
    hour = [v for v in hour if v == v]
    same = slot[jid, t // 600]
    many = len(same) >= 3
    fu, fh = fail_jobs[fail_jobs.user == x.user], fails[fails.host == host]
    since = lambda f, days: ((f.end < t) & (f.end >= t - days * 86400)).sum()
    return dict(cpu=x.cpu, mem=x.mem, memc=x.memc, nfs=np.log1p(max(x.nfs, 0)) if x.nfs == x.nfs else np.nan, blk=np.log1p(max(x.blk, 0) * 1000) if x.blk == x.blk else np.nan,
                dm30=change(3, 2100), dm60=change(6, 3900), cpumean=np.mean(hour) if hour else np.nan, cpumin=min(hour) if hour else np.nan,
                mempeak=np.nanmax(mem) if (mem == mem).any() else np.nan, cpudev=x.cpu - same.cpu.median() if many else np.nan, memdev=x.mem - same.mem.median() if many else np.nan,
                elapsed=(t - x.start) / 3600, left=x.limit / 60 - (t - x.start) / 3600, nodes=x.nodes, queue=queues.index(x.queue) if x.queue in queues else -1,
                user1=since(fu, 1), user7=since(fu, 7), user30=since(fu, 30), host7=since(fh, 7), host30=since(fh, 30), host90=since(fh, 90), all24=since(fail_jobs, 1))


second = pd.DataFrame([inputs(t, h, j) for t, h, j in zip(first.t, first.host, first.jid)])
rows = []
for c in second.columns:
    a, b = first[c].to_numpy(float), second[c].to_numpy(float)
    scale = {"dm30": first.mem, "dm60": first.mem, "cpudev": 100, "memdev": first.mem}.get(c, np.abs(b))
    differs = (np.isnan(a) != np.isnan(b)) | (np.abs(a - b) > 1e-3 * np.maximum(scale, 1))       # the first program keeps usage as 16-bit numbers
    rows.append(dict(system="stampede", input=c, rows=len(a), before_loss=int(first.before_loss.sum()), not_zero=int((np.nan_to_num(b) != 0).sum()), different=int(differs.sum()),
                     largest_difference=float(np.nanmax(np.abs(a - b))) if (a == a).any() else np.nan))
T = pd.DataFrame(rows)
old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
pd.concat([old[old.system != "stampede"] if len(old) else old, T], ignore_index=True).to_csv(OUT, index=False)
print(len(T), "inputs,", len(first), "rows,", len(first) * len(T), "values,", int(T.different.sum()), "different")
print(T.to_string())
