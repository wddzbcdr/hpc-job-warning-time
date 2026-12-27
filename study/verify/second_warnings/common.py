"""Shared by the programs in this folder: the warnings of the single rules and the counted events, from one list of messages."""
import numpy as np
import pandas as pd

HOUR, SPAN = 3_600_000_000, 10**15                                       # microseconds; SPAN keeps the units apart in one sorted key


def follow(key, wait):
    """rows of key (unit * SPAN + time, sorted) at which a warning is given: the first of a unit, then the first at least `wait` later"""
    if not len(key):
        return np.zeros(0, int)
    following = np.searchsorted(key, key + wait)                           # first row at least `wait` later, may be on the next unit
    unit = key // SPAN
    at = np.flatnonzero(np.r_[True, unit[1:] != unit[:-1]])
    out = []
    while len(at):
        out.append(at)
        n = following[at]
        n, u = n[n < len(key)], unit[at][n < len(key)]
        at = n[unit[n] == u]
    return np.sort(np.concatenate(out))


def make_lists(d, system, work, origin=0):
    """d: one row per message with the columns unit (0 or more), t (seconds, all later than origin), message and fatal"""
    t = np.round((d.t - origin) * 1e6).astype("int64")
    assert 0 <= t.min() and t.max() < SPAN and d.unit.min() >= 0 and d.unit.max() < 9000
    d["key"] = d.unit.astype("int64") * SPAN + t
    fatal, d = np.sort(d.key[d.fatal].values), d.loc[~d.fatal, ["message", "key"]]
    first = np.r_[True, (fatal[1:] // SPAN != fatal[:-1] // SPAN) | (fatal[1:] - fatal[:-1] > 24 * HOUR)]
    pd.DataFrame({"unit": fatal[first] // SPAN, "t": origin + fatal[first] % SPAN / 1e6}).to_parquet(f"{work}/second_{system}_events.parquet", index=False)
    print(system, "fatal events on a unit", len(fatal), "counted", int(first.sum()), "| other messages on a unit", len(d), "of", d.message.nunique(), "kinds", flush=True)
    out = []
    for message, key in d.groupby("message", observed=True).key:
        key = np.sort(key.values)
        for c in (1, 3, 10, 30):
            full = np.arange(c - 1, len(key))
            full = full[key[full] - key[full - c + 1] <= HOUR] if c > 1 else full
            k = key[full][follow(key[full], HOUR)]
            out.append(pd.DataFrame({"rule": f"{message} c={c}", "unit": (k // SPAN).astype(np.int32), "t": origin + k % SPAN / 1e6}))
    out = pd.concat(out, ignore_index=True).astype({"rule": "category"})
    out.to_parquet(f"{work}/second_{system}_warnings.parquet", index=False)
    print(system, "rules with a warning", out.rule.nunique(), "warnings", len(out), flush=True)


def renumber(a, b):
    """number in b of every unit of a, from the warnings whose rule and time (ms) occur once in both lists"""
    x, y = (d.drop_duplicates(["rule", "ms"], keep=False) for d in (a, b))
    m = x.merge(y, on=["rule", "ms"], suffixes=("", "_second")).groupby("unit").unit_second.agg(["min", "max", "size"])
    assert (m["min"] == m["max"]).all() and m["min"].is_unique, "one number stands for two boards"
    return m["min"]
