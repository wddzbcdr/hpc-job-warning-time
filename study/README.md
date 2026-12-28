# How much warning time do running HPC jobs actually get?

Code, plans, reduced tables and result files of the study by Baicheng Zong. It uses public data only. The manuscript is not part of this repository.

## What is here

| Path | Content |
| --- | --- |
| `data/tables/` | reduced tables of five systems (jobs, lost jobs, warnings, counted events); `reproduce.sh` starts from them. `data/tables_mira_task/` counts lost tasks instead of lost jobs on Mira |
| `results/` | the result files behind the paper. `results/SOURCES.csv` names for each one the script that made it, what the script needs, and whether `reproduce.sh` computes it again |
| `results/ledger/` | every lost job of the samples with its public job number, unit, times and incident |
| `results/superseded/` | results that later ones replaced, kept for the record |
| `toolkit/` | the Python library `jobclock` with the two tests, and its 43 tests; `toolkit/examples/` makes the selections of the paper |
| `verify/` | second programs that compute the results again without the first ones |
| `code/` | the analysis scripts; the first letters give the group (table below) |
| `paper/` | scripts that write the tables and figures of the paper from `results/`, and their output |
| `plans/` | plans written before the results were computed (in Chinese, with an English list) |
| `MANIFEST.sha256` | checksums; `python3 freeze.py verify` compares |

## Compute the results again

```
cd study
pip install -r requirements.txt          # Python 3.13
bash reproduce.sh /path/to/new/folder 3  # 3 processes, 45 to 60 minutes, 8 GB of memory, no download
```

This runs the tests of the library, all selections on the five systems with every setting, the second programs that need no raw data, the two positive controls (false warnings at random, and those of real predictors), the savings with resampled weeks, the shifts in time, the checkpoint policies, and the tables and figures. It ends with a comparison of every number with the stored `results/`.

What it does not compute again needs the raw records, which are public but large (tens of gigabytes) and partly behind a registration: the training of the learned models, the clocks of each system, the replays with random units (those of the single rules are computed again by a second program), and the raw readings. The scripts that made these results are in `code/`. They come from a research log, not from a package: they expect their inputs in `/tmp/work` and similar folders, and they do not run from a fresh download.

## Use the two tests on your own system

`toolkit/README.md` explains the input tables, the order of use and the assumptions. It needs only tables of times: losses, warnings and jobs.

## Corrections that a reader should know

The plans of the corrections were written before the results were computed again, and `results/superseded/` keeps the old files.

1. The first list of lost jobs on Marconi100 counted every job on a node that fell silent and rebooted. Many of these jobs had completed (plan Z).
2. The second list dated 17 of the 770 losses too early, because the node went on to complete other jobs after its heartbeat had stopped (plan AB). The predictors that were trained again with the loss time (`b10`) were not trained once more after this correction.
3. The event log of Mira had been read incompletely: for two months of 2013 the severity of fatal events is written with blanks behind it, and 0.12% of the events have times without a fraction of a second (plan AC).
4. Some jobs on Mira had been given wrong midplanes, because the place had been derived from the name of the partition (plan AD).
5. Rates per day and per month had been divided by calendar time although the records have gaps (plan AE).
6. The simulation of how many months of records both tests need counted chance hits in the wrong way (plan AG).
7. The first version of the two tests charged for all warnings but credited only timely ones on the failing unit (plan Q). It is a row of the robustness table.
8. Two smaller ones without a plan: the adapted checkpoint intervals of Theta had counted 21 jobs too many as lost (`results/superseded/before_theta_jobs/`), and a few results on the next job on Stampede came from an older version of their program (`before_clip/`).

The choices of the four standards did not change with corrections 3 to 6 and 8. Files that need the raw records and were made before version 0.4.1 of the library hold an older upper limit in the column `saved_high`: some in `results/learned/`, `results/whenonly/deploy_scores.csv`, `results/intrepid/intrepid_rules.csv`, `results/stampede/k1_rules.csv`, `results/netop/u4_theta_rules.csv`, `results/checks/theta_cut_lists_rules.csv` and `results/anyunit/q1_*`. The paper takes its verdicts from `results/final4/`.

## Script groups

| Prefix | Question |
| --- | --- |
| `settings` | cost of a checkpoint and interval of the schedule, one place for all scripts |
| `af1`, `af2_final.sh` | tables of Marconi100; the frozen selections (`results/final4/`) |
| `ab2`, `ag2` | checkpoint intervals from earlier data |
| `ab4`–`ab7` | the whole selection repeated with random units |
| `ac1`, `ad1`, `ad2`, `l0`–`l2`, `m0_features`, `m1_learn` | learned models on Mira, Theta and Stampede |
| `ac2`, `ac5`, `ae2`, `ae3` | list of every lost job; counts and checks that use it |
| `ac3`, `ac4`, `ac6` | later savings minus costs with resampled weeks; table of all budgets; distinct incidents |
| `ae1`, `an1` | do the inputs of the models use anything from the future? |
| `ag1`, `ag3`–`ag5`, `ao2` | are the times of the warnings worth something? |
| `ai1`, `s1`–`s8`, `c1`–`c3` | clocks, sample funnel and errors of the loss time on Marconi100 |
| `ak1`–`ak4`, `al1`, `m1_ras`–`m12` | from the raw files of Mira to its tables |
| `t1`–`t7`; `y1`–`y4` | Theta; Intrepid |
| `j0`–`j2`, `k1`–`k4` | Stampede |
| `b1`–`b13` | our three predictors on Marconi100, from the replay of the first paper |
| `aq1`–`aq7` | GRAAFE, a graph network that others published for Marconi100, under the same tests (`results/graafe/`) |
| `ar1` | the failure shown as an example in the paper, chosen by a rule |
| `e1`–`e8` | how long interrupted jobs had run, on all systems |
| `n1_who_when`–`n7`, `z_when`, `z1`–`z11` | does a score know which job is at risk, or when? |
| `o1`–`o5` | what checkpoint intervals adapted to the risk are worth |
| `r1_nextjob`, `n0`–`n3` | does a warning help the next job? |
| `r3_robust`, `r4` | other settings, wrong loss times |
| `u1`–`u4`, `v6`–`v10`, `x5` | an operator without tests; policies and their 95% intervals; months of records; ranking by failure history |
| `g1`–`g14` | first controls with predictors of known value |
| `h0`, `h1_cray`; `lisa_*`, `s_lisa`; `a0`–`a5`; `p0_philly`, `p1_philly` | Cray XC30; SURF Lisa; Seren and MIT Supercloud; Philly |
| `d1`, `d2`, `r5`, `t1_robust`, `v1`–`v5`, `x1`–`x4`, `exp*`, `sc_*`, `summit_*`, `sys_*` | earlier versions and first exploration, kept for the record |

## Data sources

The reduced tables and result files are derived from the sources below. Please cite the sources when you use them. Their own terms still apply.

| Data | Source |
| --- | --- |
| Marconi100 | M100 ExaData, doi:10.1038/s41597-023-02174-3, CC BY 4.0; 15-minute release doi:10.5281/zenodo.7541722 |
| GRAAFE | code and trained weights, https://gitlab.com/ecs-lab/GRAAFE, Apache 2.0; Molan et al., Future Generation Computer Systems, 2024, doi:10.1016/j.future.2024.06.032. They are not copied here; `code/aq1_graafe.py` reads them |
| Mira, Theta, Intrepid | Argonne Leadership Computing Facility, https://reports.alcf.anl.gov/data (free registration). This data was generated from resources of the Argonne Leadership Computing Facility, which is a DOE Office of Science User Facility supported under Contract DE-AC02-06CH11357. |
| Stampede | FRESCO, https://www.frescodata.xyz |
| Seren | AcmeTrace, https://huggingface.co/datasets/Qinghao/AcmeTrace, CC BY 4.0 |
| SURF Lisa | doi:10.5281/zenodo.13625495, CC BY 4.0 |
| Cray XC30 logs | doi:10.5281/zenodo.4114171 |
| Philly | https://github.com/msr-fiddle/philly-traces |
| Helios | https://github.com/S-Lab-System-Group/HeliosData; Hu et al., SC 2021, doi:10.1145/3458817.3476223 |
| MIT Supercloud | https://dcc.mit.edu, CC BY-NC-ND 4.0; only counts are given here |
| Eagle | doi:10.7799/1722950, provided by DOE, NREL and the Alliance |
| Adastra | doi:10.5281/zenodo.21834931 |
| CC-IN2P3 | doi:10.5281/zenodo.18668107 |

## Licence

Code: MIT (see `../LICENSE`). Reduced tables, result files and plans: CC BY 4.0, with credit to the data sources above.
