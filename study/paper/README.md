# Reproduce the study figures

From `study/`, install the packages listed in `requirements.txt` in a Python 3.13 environment. Then run the following command.

```bash
python3 -I paper/figures.py results /path/to/new/figures data/tables
```

The script writes the 14 main figures and supplementary Figure S1 as vector PDFs. It reads archived results and, for Figure 4, `mira_losses.parquet` and `theta_losses.parquet` from `data/tables/`. It does not retrain predictors or draw new bootstrap samples. Use a separate output directory to preserve the archived copies in `paper/figures/`. Font metrics and PDF bytes can vary across software versions.

| Figures | Script |
| --- | --- |
| 1, 6, 8 | `paper/redraw_extra.py` |
| 2, 5, 7, 14 | `paper/redraw_figures.py` |
| 3, 4, 9–13 | `paper/redraw_remaining.py` |
| S1 | `paper/paired.py` |

Figure 2 marks the first recorded score after the last heartbeat. Figure S1 plots paired estimates from the archived results. This figure update leaves the data, analysis routines and numerical results unchanged.
