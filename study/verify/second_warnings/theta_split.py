"""Why do some warnings of Theta differ between the first and the second program? The first one keeps a message once per node, minute and job, the second one once
per node and minute. The program joins the messages of the first one over the jobs and compares them with the messages of the second one.

It also counts for every month how many messages of a node name the job that ran there.

usage: theta_split.py FIRST SECOND OUT.csv MONTHS.csv     FIRST: monthly files of code/t1_reduce.py, SECOND: files of `theta.py extract`"""
import glob
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FIRST, SECOND, OUT, MONTHS = sys.argv[1:5]
place = re.compile(r"c(\d+)-(\d+)c(\d)s(\d+)(?:a\d+)?n(\d)$")


def node(name):
    m = place.match(name)
    return ((int(m[2]) * 12 + int(m[1])) * 3 + int(m[3])) * 64 + int(m[4]) * 4 + int(m[5]) if m else -1


KEY = ["node", "message", "fatal", "minute"]
total = {"first": 0, "first folded": 0, "second": 0, "same": 0, "minutes with two jobs": 0}
months = []
second = sorted(glob.glob(f"{SECOND}/theta_2*.parquet"))
for f in sorted(x for x in glob.glob(f"{FIRST}/2*.parquet") if not x.endswith("_msg.parquet")):
    d = pq.read_table(f, columns=["COMPONENT_NAME", "COMPONENT_TYPE_STRING", "ERROR_CATEGORY_STRING", "ERROR_CODE", "fatal", "COBALT_JOBID", "minute", "t"],
                      filters=[("COMPONENT_TYPE_STRING", "in", ["rt_node", "rt_aries_nic"]), ("ERROR_CATEGORY_STRING", "!=", "GHAL_ARIES_INFORMATIONAL")]).to_pandas()
    d["message"] = np.where(d.COMPONENT_TYPE_STRING == "rt_aries_nic", "NIC ", "") + d.ERROR_CATEGORY_STRING.astype(str) + " " + d.ERROR_CODE.astype(str)
    d["node"] = d.COMPONENT_NAME.map({n: node(n) for n in d.COMPONENT_NAME.unique()})
    d["fatal"] = d.fatal == 2
    g = d.groupby(KEY, observed=True).agg(t=("t", "min"), n=("t", "size")).reset_index()
    s = pd.read_parquet(next(x for x in second if f"theta_{f[-14:-8]}" in x), columns=KEY + ["t"])
    own = d[d.COMPONENT_TYPE_STRING == "rt_node"]
    months.append(dict(month=f"{f[-14:-10]}-{f[-10:-8]}", messages_of_nodes=len(own), with_a_job=int(own.COBALT_JOBID.notna().sum())))
    total["first"] += len(d)
    total["first folded"] += len(g)
    total["second"] += len(s)
    total["same"] += len(g.merge(s, on=KEY + ["t"]))
    total["minutes with two jobs"] += int((g.n > 1).sum())
pd.DataFrame([total]).to_csv(OUT, index=False)
pd.DataFrame(months).to_csv(MONTHS, index=False)
print(total)
