# HPC job warning time

How much of a reported warning can a running job actually use? This Python tool replays warnings on the units allocated to each job. It measures time left before a loss, counts incidents reached, and estimates the extra work a checkpoint could save.

**What is here.** The repository has two parts.

| Folder | Content |
| --- | --- |
| [`warningtime/`](warningtime), `docs/`, `examples/`, `tests/` | a small stand-alone tool with a synthetic example, described on this page. It is an independent implementation of selected evaluation methods and needs only the standard library |
| [`study/`](study) | the code, dated plans, reduced tables and result files of the study *How Much Warning Time Do Running HPC Jobs Actually Get?* by Baicheng Zong, with a script that computes the results again. Start with [its README](study/README.md) |

The raw logs of the machines and the trained predictors are not included. They come from public sources, which [the study lists](study/README.md#data-sources).

## Quick start

Use Python 3.10 or newer from the repository root. The tool runs offline with the standard library.

```sh
python3 -m warningtime examples/demo --units 6 --interval-s 3600
python3 -m unittest discover -s tests -v
```

The first command prints JSON. Compare it with [the expected output](examples/demo/expected.json). The second runs the tests, including an exhaustive check of random warning placement on a small machine.

## Read the example

In the [synthetic data](examples/demo), job `alpha` loses a node at second 7,200. The scheduler records the end at 8,400. The monitoring label changes at 8,700. A hypothetical warning 15 minutes before each record gives three different answers.

| Reference clock | Warning time (s) | Time left at the loss | Can a 5-minute checkpoint finish? |
| --- | ---: | ---: | :---: |
| Estimated loss | 6,300 | 15 min | Yes |
| Recorded job end | 7,500 | −5 min | No |
| Monitoring label | 7,800 | −10 min | No |

The replay uses the separate [warning log](examples/demo/warnings.csv). Four of five raw signals survive the unit quiet period, forming two notifications. One of two incidents receives a timely warning. The expected count under independent random placement is 0.875.

Job `alpha` takes an extra checkpoint at second 6,000. Its last periodic snapshot was at 3,600. The gain is 2 nodes × 2,400 seconds = 4,800 node-seconds. Extra writes cost 600 for `alpha`, 780 for `gamma` and 240 for `delta`. The net gain is **3,180 node-seconds** in this example.

## Evaluate another trace

Place [three CSV files](docs/method.md#input-tables) in a directory. Use one machine, one time origin and one policy per run. Include jobs that completed normally, since warnings can trigger writes on them too.

```sh
python3 -m warningtime examples/demo --units 6 --nominal-lead-s 900 --guard-s 120 --interval-s 3600
python3 -m warningtime --help
```

The JSON includes the supplied job and incident IDs. Keep reports from private traces out of version control.

For exact definitions, boundary conventions and limitations, see [the evaluation method](docs/method.md). The [Python API](warningtime/__init__.py) accepts the same inputs as typed records.

```python
from warningtime import Job, Loss, Policy, Warning, evaluate

job = Job("j1", 0, 8400, ("n1", "n2"), 2, 300)
loss = Loss("j1", "incident1", 7200, 8700)
report = evaluate([job], [loss], [Warning(6000, "n2")], Policy(unit_count=6))
assert report["incidents"]["warned"] == 1
```

## Licence

Code: [MIT](LICENSE). Reduced tables, result files and plans in `study/`: CC BY 4.0, with credit to [the data sources](study/README.md#data-sources), whose own terms still apply.
