"""Warnings of the single rules and the counted events of Mira and Intrepid, from the public event logs and the text of the paper.

usage: bluegene.py extract mira|intrepid RAW WORK [PART OF]    keeps time, message, severity, place and partition of every event
       bluegene.py list    mira|intrepid WORK                  makes the warnings of all rules and the counted events

Messages are the events of severity WARN (Mira) or ERROR (Intrepid, whose log has no other events that are not fatal) that name a node board.
A rule: the same message appears at least c times on one node board within 60 minutes (c = 1, 3, 10, 30). The
warning has the time of the event that completes the count, and the board stays silent for 60 minutes after a warning. A fatal event
counts if its board had none in the 24 hours before. This program shares no code with the folder code/ and reads nothing from
results/ or data/."""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

STEP, SYSTEM = sys.argv[1:3]
ORIGIN = {"mira": pd.Timestamp("2013-01-01"), "intrepid": pd.Timestamp("2012-01-01")}[SYSTEM]
USED = {"mira": "WARN", "intrepid": "ERROR"}[SYSTEM]
COLUMNS = {"mira": 16, "intrepid": 8}[SYSTEM]                              # racks in a row; rows and columns are written as hexadecimal digits
BOARD = re.compile(r"R([0-9A-F])([0-9A-F])-M([01])-N([0-9]{2})")


def boards(places):
    """number of the node board that a place such as R1A-M0-N07-J12 lies on, -1 if it names none"""
    n = np.full(len(places), -1, np.int32)
    for i, p in enumerate(places.to_pylist()):
        m = BOARD.match(p or "")
        if m:
            row, column, midplane, board = int(m[1], 16), int(m[2], 16), int(m[3]), int(m[4])
            n[i] = ((row * COLUMNS + column) * 2 + midplane) * 16 + board
    return n


def extract(raw, work, part=0, of=1):
    for f in sorted(glob.glob(f"{raw}/ANL-ALCF-RE-{SYSTEM.upper()}_*.csv.gz"), key=os.path.getsize, reverse=True)[part::of]:
        out = f"{work}/{SYSTEM}_{os.path.basename(f)[-24:-7]}.parquet"
        if os.path.exists(out):
            continue
        keep = ["MSG_ID", "SEVERITY", "EVENT_TIME", "LOCATION", "BLOCK"]
        reader = csv.open_csv(f, read_options=csv.ReadOptions(block_size=1 << 24), parse_options=csv.ParseOptions(newlines_in_values=True),
                              convert_options=csv.ConvertOptions(include_columns=keep, column_types={k: pa.string() for k in keep}))
        w, n = None, 0
        for b in reader:
            t = pc.strptime(pc.utf8_slice_codeunits(b["EVENT_TIME"], 0, 19), "%Y-%m-%d %H:%M:%S", "s")
            fraction = pc.cast(pc.if_else(pc.greater(pc.utf8_length(b["EVENT_TIME"]), 19), pc.utf8_slice_codeunits(b["EVENT_TIME"], 19, 30), "0"), pa.float64())
            place = pc.dictionary_encode(pc.utf8_trim_whitespace(b["LOCATION"]))
            unit = boards(place.dictionary)[place.indices.to_numpy()]
            severity = pc.utf8_trim_whitespace(b["SEVERITY"])
            d = pa.table({"t": pc.add(pc.cast(pc.subtract(t, pa.scalar(ORIGIN.to_pydatetime(), pa.timestamp("s"))), pa.int64()), fraction),
                          "message": pc.dictionary_encode(pc.utf8_trim_whitespace(b["MSG_ID"])), "fatal": pc.equal(severity, "FATAL"),
                          "unit": pa.array(unit), "partition": pc.dictionary_encode(pc.utf8_trim_whitespace(b["BLOCK"]))}).filter(pc.is_in(severity, pa.array(["FATAL", USED])))
            w = w or pa.parquet.ParquetWriter(out + ".part", d.schema)
            w.write_table(d)
            n += len(b)
        w.close()
        os.replace(out + ".part", out)
        print(os.path.basename(f), n, "events", flush=True)


def make_list(work):
    d = pd.concat([pa.parquet.read_table(f, columns=["t", "message", "fatal", "unit"], filters=[("unit", ">=", 0)]).to_pandas() for f in sorted(glob.glob(f"{work}/{SYSTEM}_2*.parquet"))], ignore_index=True)
    common.make_lists(d, SYSTEM, work)


if STEP == "extract":
    extract(*sys.argv[3:5], *map(int, sys.argv[5:7]))
else:
    make_list(sys.argv[3])
