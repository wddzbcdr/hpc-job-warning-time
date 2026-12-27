"""Addendum Y2: the learned models of Mira, Theta and Stampede once more without the time limit that the user asked for.

The scripts of the main analysis run unchanged except for the list of input columns and the folders. Left out: the requested
time and the remaining time on Mira and Theta (columns wall and left), the remaining time on Stampede (column left).
usage: ac1_nolimit.py mira|theta OUT THREADS
       ac1_nolimit.py stampede OUT rows PART PARTS | fit SEED THREADS | score PART PARTS THREADS"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
system, out = sys.argv[1], sys.argv[2].rstrip("/") + "/"
os.makedirs(out, exist_ok=True)


def swap(text, pairs):
    for old, new in pairs:
        assert text.count(old) >= 1, old
        text = text.replace(old, new)
    return text


if system == "stampede":
    src = swap((HERE / "m1_learn.py").read_text(), [
        ("O=P+'m/'", f"O={out!r}"),
        ("SETS={'usage':list(range(12)),'job':list(range(12,23)),'both':list(range(23))}",
         "NL=[12]+list(range(14,23)); SETS={'job':NL,'both':list(range(12))+NL}; assert COL[13]=='left'")])
    sys.argv = ["m1_learn.py"] + sys.argv[3:]
else:
    for name in ("in.npz", "losses.parquet"):
        link = Path(out + f"{system}_{name}")
        if not link.exists():
            link.symlink_to(f"/tmp/work/learn/{system}_{name}")
    src = swap((HERE / "l1c_learn.py").read_text(), [
        ("P=f'/tmp/work/learn/{SYS}_'", f"P=f'{out}{{SYS}}_'"),
        ("SETS={'job':list(range(5)),'hw':list(range(5,len(COL))),'both':list(range(len(COL)))}",
         "NL=[0,1,4]; SETS={'job':NL,'both':NL+list(range(5,len(COL)))}; assert COL[2:4]==['wall','left']")])
    sys.argv = ["l1c_learn.py", system, sys.argv[3]]
exec(compile(src, "nolimit_" + system, "exec"), {"__name__": "__main__"})
