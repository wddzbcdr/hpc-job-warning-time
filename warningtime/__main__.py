"""Run an offline evaluation from three UTF-8 CSV tables."""

import argparse
import csv
import json
from pathlib import Path

from . import Job, Loss, Policy, Warning, evaluate


def _seconds(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"expected an unsigned decimal integer, got {value!r}")
    return int(value)


def _tables(path, header, factory):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header.split(","):
            raise ValueError(f"{path}: expected header {header}")
        for row in reader:
            if len(row) != len(header.split(",")):
                raise ValueError(f"{path}:{reader.line_num}: wrong number of columns")
            try:
                yield factory(*row)
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc


def _job(name, start, end, units, nodes, duration):
    return Job(name, _seconds(start), _seconds(end), tuple(units.split("|")),
               _seconds(nodes), _seconds(duration))


def _loss(name, incident, loss, label):
    return Loss(name, incident, _seconds(loss), _seconds(label) if label else None)


def load(directory: Path, policy: Policy) -> dict:
    jobs = _tables(directory / "jobs.csv", "job_id,start_s,end_s,units,nodes,checkpoint_s", _job)
    losses = _tables(directory / "losses.csv", "job_id,incident_id,loss_s,label_s", _loss)
    warnings = _tables(directory / "warnings.csv", "time_s,unit",
                       lambda t, u: Warning(_seconds(t), u))
    return evaluate(jobs, losses, warnings, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with jobs.csv, losses.csv and warnings.csv")
    parser.add_argument("--units", type=int, required=True, help="all machine units, including idle units")
    parser.add_argument("--nominal-lead-s", type=int, default=900, help="lead for clock comparison (900)")
    parser.add_argument("--guard-s", type=int, default=0, help="checkpoint completion margin (0)")
    parser.add_argument("--interval-s", type=int, default=0, help="baseline period, 0 disables it (0)")
    args = parser.parse_args()
    try:
        policy = Policy(args.units, args.nominal_lead_s, args.guard_s, args.interval_s)
        result = load(args.directory, policy)
    except (OSError, csv.Error, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
