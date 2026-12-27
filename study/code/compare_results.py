"""Compares freshly computed result files with the stored ones, number by number.

usage: compare_results.py NEW STORED [relative tolerance, default 1e-9]
Every csv, parquet and tex file under NEW is compared with the file of the same path under STORED. Exit code 1 if anything
differs or if a file has no counterpart."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

new, stored = Path(sys.argv[1]), Path(sys.argv[2])
tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9


def difference(a, b):
    """empty text if the two tables hold the same numbers and words"""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return f"other shape or columns: {a.shape} against {b.shape}"
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.isclose(x.astype(float), y.astype(float), rtol=tolerance, atol=1e-9, equal_nan=True).all():
                return f"column {c}"
        elif not (x.astype(str).values == y.astype(str).values).all():
            return f"column {c}"
    return ""


total = {}
for path in sorted(new.rglob("*")):
    if path.suffix not in (".csv", ".parquet", ".tex"):
        continue
    name, other = path.relative_to(new), stored / path.relative_to(new)
    group = total.setdefault(name.parts[0], [0, 0, 0])
    if not other.exists():
        group[2] += 1
        print("no stored file:", name)
        continue
    if path.read_bytes() == other.read_bytes():
        group[0] += 1
        continue
    if path.suffix == ".tex":
        text = "text"
    else:
        read = pd.read_csv if path.suffix == ".csv" else pd.read_parquet
        text = difference(read(path), read(other))
    group[1 if text else 0] += 1
    if text:
        print("DIFFERENT:", name, "-", text)
print(f"{'folder':14s}{'same':>8s}{'different':>11s}{'no stored':>11s}")
for k, v in total.items():
    print(f"{k:14s}{v[0]:8d}{v[1]:11d}{v[2]:11d}")
same, different, missing = (sum(v[i] for v in total.values()) for i in range(3))
print(f"{'all':14s}{same:8d}{different:11d}{missing:11d}")
sys.exit(1 if different or missing else 0)
