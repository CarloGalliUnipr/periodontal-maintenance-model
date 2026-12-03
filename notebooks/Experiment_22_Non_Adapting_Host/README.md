# Experiment 22: a host that does not adapt

Both hosts compared in the paper adapt: the slowly adapting host and the instantly adapting host share every equilibrium and differ only in the speed of adaptation. Experiment 22 adds a host that does not adapt at all (α = 0) as a reference, on the 12 sets of the Experiment 21B panel at six recall intervals (Fig. 4B). It also contains the horizon check of Experiment 21B: the 35 cells with a margin below 1.05 recomputed with three times the follow-up (Supporting Information, Section S5.4).

Unlike the other experiments, these were run as Python scripts outside Colab (24 November 2026, `periomemory` 1.0.0).

| File | What it does |
|---|---|
| `alpha0.py` | Thresholds of the α = 0 host (static folds, persistent inflammation, attachment loss) on the 21B panel; about 25 minutes |
| `horizon3.py` | The 21B cells with damage margin < 1.05, recomputed with three times the follow-up |
| `run_experiment_22.py` | Reruns either script from the repository alone (see below) |

Both scripts execute two code cells of `../Experiment_21_Scope_of_Protection.ipynb`: cell 4 (the numerical core of Experiment 18: period-map continuation and `sim_threshold`) and cell 5 (`damage_threshold`). `run_experiment_22.py` copies those cells into a temporary folder, unpacks the Experiment 18S and 21 exports from `../../results/`, and runs the scripts:

```bash
python -I notebooks/Experiment_22_Non_Adapting_Host/run_experiment_22.py my_output alpha0
python -I notebooks/Experiment_22_Non_Adapting_Host/run_experiment_22.py my_output horizon3 --T 60   # one cell, a few minutes
```

The archived outputs, `alpha0_panel.csv` and `horizon3_low_cells.csv`, are in `../../results/Experiment_22_Non_Adapting_Host_EXPORT.zip`, with a README describing every column.
