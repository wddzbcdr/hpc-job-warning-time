"""Warnings of the single rules and the counted events of Theta, from the public hardware error logs and the text of the paper.

usage: theta.py extract RAW WORK [PART OF]   one row per node, message and minute (about 28 GB of compressed logs)
       theta.py list    WORK                 makes the warnings of all rules and the counted events

Messages are the records of a node or of its network interface that the log does not call informational; the code 65023
("Software Asserted Error") is left out. A message that a node repeats within the same minute counts once. A machine check is
fatal if bits 61 (uncorrected) and 57 (processor context corrupt) of its status register are set; the marks in the text of the record
are only counted, to compare them with the bits. The rules and the counting of events are the same as in bluegene.py. The program shares no code with the folder code/ and reads nothing from results/ or data/."""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

STEP = sys.argv[1]
COLUMNS = ["ERROR_CODE", "ERROR_CATEGORY_STRING", "EVENT_EPOCH_TS", "COMPONENT_NAME", "COMPONENT_TYPE_STRING", "ERROR_MAP_JSON", "INFO_MMR_JSON"]


def node(names):
    """number of the node in the machine, -1 if the name is not that of a node or of its network interface"""
    m = pc.extract_regex(names, r"^c(?P<column>\d+)-(?P<row>\d+)c(?P<chassis>\d+)s(?P<slot>\d+)(?:a\d+)?n(?P<node>\d+)$")
    g = lambda k: pc.fill_null(pc.cast(pc.if_else(pc.equal(pc.struct_field(m, k), ""), None, pc.struct_field(m, k)), pa.int64()), -10**6).to_numpy(zero_copy_only=False)
    n = ((g("row") * 12 + g("column")) * 3 + g("chassis")) * 64 + g("slot") * 4 + g("node")
    return np.where(n < 0, -1, n)


def extract(raw, work, part=0, of=1):
    for f in sorted(glob.glob(f"{raw}/ANL-ALCF-HARDWAREERROR-THETA_*.csv.gz"), key=os.path.getsize, reverse=True)[part::of]:
        out = f"{work}/theta_{os.path.basename(f)[-24:-7]}.parquet"
        if os.path.exists(out):
            continue
        p = subprocess.Popen(f"zcat '{f}' | LC_ALL=C grep -aE '^\"ERROR_CODE\"|\"rt_node\"|\"rt_aries_nic\"' | LC_ALL=C grep -avF INFORMATIONAL", shell=True, stdout=subprocess.PIPE)
        reader = csv.open_csv(p.stdout, read_options=csv.ReadOptions(block_size=1 << 25, use_threads=False),
                              convert_options=csv.ConvertOptions(include_columns=COLUMNS, column_types={k: pa.string() for k in COLUMNS}))
        kept, marks, n = [], {}, 0
        fold = lambda x: x.groupby(["node", "message", "fatal", "minute"], observed=True, sort=False).agg(t=("t", "min"), n=("n", "sum")).reset_index()
        for b in reader:
            n += len(b)
            check = pc.match_substring(b["ERROR_CATEGORY_STRING"], "MCE").to_numpy(zero_copy_only=False)
            fatal = np.zeros(len(b), bool)
            if check.any():
                c = b.filter(pa.array(check))
                status = pc.cast(pc.struct_field(pc.extract_regex(c["INFO_MMR_JSON"], r"^\[\d+, \d+, (?P<s>\d+),"), "s"), pa.uint64()).to_numpy(zero_copy_only=False)
                assert not np.isnan(status.astype(float)).any()
                bits = (status >> np.uint64(61) & np.uint64(1)) * 2 + (status >> np.uint64(57) & np.uint64(1))
                text = pc.match_substring(c["ERROR_MAP_JSON"], '"UC": 1').to_numpy(zero_copy_only=False) * 2 + pc.match_substring(c["ERROR_MAP_JSON"], '"PCC": 1').to_numpy(zero_copy_only=False)
                fatal[check] = bits == 3
                for k, v in zip(*np.unique(bits.astype(int) * 10 + text.astype(int), return_counts=True)):
                    marks[int(k)] = marks.get(int(k), 0) + int(v)
            d = pd.DataFrame({"node": node(b["COMPONENT_NAME"]), "t": pc.cast(b["EVENT_EPOCH_TS"], pa.int64()).to_numpy(), "fatal": fatal, "n": 1})
            nic = np.where(pc.equal(b["COMPONENT_TYPE_STRING"], "rt_aries_nic").to_numpy(zero_copy_only=False), "NIC ", "")
            d["message"] = pd.Categorical(pd.Series(nic) + b["ERROR_CATEGORY_STRING"].to_pandas().astype(object) + " " + b["ERROR_CODE"].to_pandas().astype(object))
            d["minute"] = d.t // 60
            kept.append(fold(d.astype({"message": str})))
            if len(kept) > 30:
                kept = [fold(pd.concat(kept))]
        assert p.wait() in (0, 1)
        fold(pd.concat(kept)).assign(marks=str(marks)).to_parquet(out + ".part")
        os.replace(out + ".part", out)
        print(os.path.basename(f)[-24:-7], "records", n, "status bits and text marks (10 * bits + text, UC = 2, PCC = 1)", marks, flush=True)


def make_list(work):
    files = sorted(glob.glob(f"{work}/theta_2*.parquet"))
    d = pd.concat([pq.read_table(f, columns=["node", "message", "fatal", "t"]).to_pandas() for f in files], ignore_index=True)
    assert len(files) == 80, "a month is missing"
    d = d[(d.node >= 0) & ~d.message.str.endswith(" 65023")].rename(columns={"node": "unit"})
    d["message"] = d.message.str.replace("GHAL_ARIES_", "").str.replace("_ERRORS", "").str.replace("_ERROR", "")          # shorter names, as in the tables of the paper
    pd.DataFrame({"first": [d.t.min()], "last": [d.t.max()]}).to_csv(f"{work}/second_theta_period.csv", index=False)
    common.make_lists(d, "theta", work, origin=1.4e9)


if STEP == "extract":
    extract(*sys.argv[2:4], *map(int, sys.argv[4:6]))
else:
    make_list(sys.argv[2])
