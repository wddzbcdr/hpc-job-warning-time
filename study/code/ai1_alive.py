"""Addendum AB: a silence of the heartbeat does not date a loss if the node was still at work.

A node that finishes a job is alive. If a job is recorded as completed on the node more than five minutes after the last heartbeat and
before the silence is over, only the collection had stopped. The end of the search is the recorded end of the lost job (list of jobs that
ended as NODE_FAIL) or the next heartbeat (every job on a node that fell silent and rebooted).
usage: ai1_alive.py WORK   (reads the files of the first version in WORK/before_AB, writes the corrected files to WORK)
  s1_failing_nodes.parquet   silent nodes of the jobs that ended as NODE_FAIL; `sil`, `back`, `boot` become empty for a node that was alive
  s7_losses.parquet          all silences that end with a new boot time; `jobs` and `nf` become 0 for a node that was alive
  silences.csv               how many silences and jobs this changes"""
import glob
import sys

import numpy as np
import pandas as pd

MARGIN = 300.                                                               # seconds, the length from which a gap counts as a silence


class Alive:
    """Did a job complete on this node between `last` + 5 minutes and `until`?"""

    def __init__(self, work):
        J = pd.concat([pd.read_parquet(f, columns=["node", "a", "e", "state", "job"]) for f in sorted(glob.glob(work + "/jobs_2[0-2]-*.parquet"))])
        J = J[J.state == "COMPLETED"].drop_duplicates(["node", "a", "e", "job"])
        self.ends = {n: np.sort(x.e.values.astype(float)) for n, x in J.groupby("node")}

    def __call__(self, node, last, until):
        e = self.ends.get(int(node))
        if e is None or not last == last:
            return False
        k = np.searchsorted(e, last + MARGIN, "right")
        return bool(k < len(e) and e[k] <= until)


def main(work):
    alive = Alive(work)
    F = pd.read_parquet(work + "/before_AB/s1_failing_nodes.parquet")
    end = pd.read_parquet(work + "/before_AB/s3_base.parquet").set_index("i").e.reindex(F.i).values.astype(float)
    F["alive"] = [alive(n, e + 60 * s, e) for n, s, e in zip(F.node, F.sil, end)]
    counts = {"silent nodes of jobs that ended as NODE_FAIL": F.sil.notna().sum(), "of them alive after the last heartbeat": F.alive.sum(), "jobs with such a node": F[F.alive].i.nunique()}
    F.loc[F.alive, ["sil", "back", "boot"]] = np.nan
    F.to_parquet(work + "/s1_failing_nodes.parquet")

    L = pd.read_parquet(work + "/before_AB/s7_losses.parquet")
    L["alive"] = [alive(n, s, e) for n, s, e in zip(L.node, L["last"], L.next)]
    q = L[L.jobs > 0]
    counts |= {"silences that end with a new boot time, with a job at the last heartbeat": len(q), "of these silences, alive after the last heartbeat": q.alive.sum(),
               "of these silences, with a job that ended as NODE_FAIL": (q.nf > 0).sum(), "with such a job and alive": q[q.nf > 0].alive.sum()}
    counts = pd.Series(counts, name="value").astype(int).rename_axis("quantity")
    print(counts.to_string())
    counts.to_csv(work + "/silences.csv")
    L.loc[L.alive, ["jobs", "nf"]] = 0
    L.to_parquet(work + "/s7_losses.parquet")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
