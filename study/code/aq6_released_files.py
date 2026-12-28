"""Addendum AH: which of the 49 released GRAAFE networks are copies of each other?

The authors' repository holds one file per rack for the horizon of 6 hours. This compares the stored weights byte by byte.
usage: python3 aq6_released_files.py REPO OUT.csv      (REPO: clone of gitlab.com/ecs-lab/GRAAFE)
columns: rack, inputs (columns that the network reads), sha256 of the weights, same_as (racks whose file holds the same weights)
"""
import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

rows = []
for rack in range(49):
    z = zipfile.ZipFile(f"{sys.argv[1]}/Online/models/24/{rack}_24.pth")
    parts = sorted(n for n in z.namelist() if "/data/" in n)                             # raw arrays; the pickle is not read
    rows.append(dict(rack=rack, inputs=len(z.read("archive/data/1")) // (4 * 300), sha256=hashlib.sha256(b"".join(z.read(n) for n in parts)).hexdigest()))
R = pd.DataFrame(rows)
R["same_as"] = [" ".join(str(x) for x in R.rack[(R.sha256 == r.sha256) & (R.rack != r.rack)]) for r in R.itertuples()]
R.to_csv(Path(sys.argv[2]), index=False)
print(len(R), "files,", R.sha256.nunique(), "different networks;", (R.same_as != "").sum(), "racks share a file")
print(R[R.same_as != ""].drop(columns="sha256").to_string(index=False))
