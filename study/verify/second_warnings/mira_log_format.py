"""What the first programs passed over in the event log of Mira (addendum AC): fatal events whose fields are padded with blanks, and times without a fraction of a second.

usage: mira_log_format.py RAW OUT.csv [VALUES.csv]        OUT: one row per file of the public log and one for all files
                                                          VALUES: every value of the three text fields that serve as filters, as written in the log"""
import collections
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

RAW, OUT = sys.argv[1:3]


def count(f):
    keep, fields = ["SEVERITY", "EVENT_TIME", "CATEGORY", "CTLACTION"], ("SEVERITY", "CATEGORY", "CTLACTION")
    reader = csv.open_csv(f, read_options=csv.ReadOptions(block_size=1 << 24), parse_options=csv.ParseOptions(newlines_in_values=True),
                          convert_options=csv.ConvertOptions(include_columns=keep, column_types={k: pa.string() for k in keep}))
    n = dict(events=0, fatal=0, fatal_padded=0, first_padded=None, last_padded=None, not_padded_between=0, no_fraction=0)
    plain, values = [], collections.Counter()
    for b in reader:
        severity, time = b["SEVERITY"], b["EVENT_TIME"]
        fatal = pc.equal(pc.utf8_trim_whitespace(severity), "FATAL")
        padded = pc.and_(fatal, pc.not_equal(severity, "FATAL"))
        n["events"] += len(b)
        n["fatal"] += pc.sum(fatal).as_py()
        n["fatal_padded"] += pc.sum(padded).as_py() or 0
        n["no_fraction"] += pc.sum(pc.less_equal(pc.utf8_length(time), 19)).as_py()
        for k in fields:
            values.update({(k, x["values"]): x["counts"] for x in pc.value_counts(b[k]).to_pylist()})
        plain.append(time.filter(pc.and_(fatal, pc.equal(severity, "FATAL"))))
        t = pc.min_max(time.filter(padded)).as_py()
        if t["min"]:
            n["first_padded"] = min(filter(None, [n["first_padded"], t["min"]]))
            n["last_padded"] = max(filter(None, [n["last_padded"], t["max"]]))
    if n["first_padded"]:                                                  # fatal events without blanks in the same weeks
        n["not_padded_between"] = sum(pc.sum(pc.and_(pc.greater_equal(x, n["first_padded"]), pc.less_equal(x, n["last_padded"]))).as_py() or 0 for x in plain)
    return dict(file=os.path.basename(f)[-24:-7], **n), values


if __name__ == "__main__":
    files = sorted(glob.glob(f"{RAW}/ANL-ALCF-RE-MIRA_*.csv.gz"))
    with ProcessPoolExecutor(2) as pool:
        parts = list(pool.map(count, files))
    d = pd.DataFrame([n for n, _ in parts])
    total = d.drop(columns=["file", "first_padded", "last_padded"]).sum()
    d = pd.concat([d, pd.DataFrame([dict(file="all", first_padded=d.first_padded.dropna().min(), last_padded=d.last_padded.dropna().max(), **total)])], ignore_index=True)
    d.to_csv(OUT, index=False)
    print(d.to_string(index=False))
    if len(sys.argv) > 3:
        values = sum((v for _, v in parts), collections.Counter())
        v = pd.DataFrame([(k, x if x is not None else "(empty)", n) for (k, x), n in values.items()], columns=["field", "value", "records"])
        v["plain"] = v.value.str.strip().str.upper()
        v["blanks_at_an_end"], v["second_spelling"] = v.value != v.value.str.strip(), v.duplicated(["field", "plain"], keep=False)
        v = v.sort_values(["field", "records"], ascending=[True, False])
        v.assign(system="mira", source="event log", value=v.value.map(repr))[["system", "source", "field", "value", "records", "blanks_at_an_end", "second_spelling"]].to_csv(sys.argv[3], index=False)
        print(v[v.second_spelling | v.blanks_at_an_end].to_string(index=False))
