# Notebooks

The notebooks that ran the computational experiments, as executed in Google Colab, with outputs stripped to keep the repository small. Their outputs are the archives in `../results/`. The last column gives the figures of the paper that draw on each experiment.

| Notebook | Experiments | Figures |
|---|---|---|
| `Experiments_01-06B_Robustness_R1-R3.ipynb` | 1–4 (equilibria, bifurcations, fold map), 5, 6 and 6B (dynamic lag against equilibrium hysteresis; quasistatic convergence), R1–R3 (robustness) | S6 (Experiment 6B) |
| `Experiment_07_Reset_Ratchet.ipynb` | 07: periodic regrowth and removal, conversion thresholds, reduced map, latency scaling, validation against LSODA | 2C, 2D; S2A |
| `Experiment_09_Structural_Memory.ipynb` | 09: attachment loss as a persistent niche, regimes of recovery, treatment ladder | S11 |
| `Experiment_10_Daily_Home_Care.ipynb` | 10: daily brushing nested in recall | S1 |
| `Experiment_12_Episodic_Activity.ipynb` | 12: random plaque peaks, onset without therapy, treatment on detection | S10A |
| `Experiment_13_Resolving_Niche.ipynb` | 13: niche partly resolving with inflammation | S11C |
| `Experiment_14_Revision.ipynb` | 14A–14F; the package in `../src/` is a cleaned copy of its model and protocol code; 14E is the 300-set parameter sample | parameter sample |
| `Experiment_15_Model_Revision.ipynb` | 15: model revision; its export is an input of Experiment 16 | — |
| `Experiment_16_Revision_Figures.ipynb` | 16: episodic activity with treatment on detection (panel data) | S10B–E |
| `Experiment_18_Periodic_Forcing.ipynb` | 18A exact tolerated peak under periodic removal; 18B latency near the fold; 18C reduced map across the 240 sampled sets; 18D margin map on the grid | 2A; S2B, S7, S8 |
| `Experiment_18S_Patch.ipynb` | 18S1 reduced-map fold; 18S2 completed 18C and 18D tables; 18S3 orbits of the three patterns; 18S4 memory rate against recall interval | 1C, 3A; S2C, S3, S7 |
| `Experiment_20_Damage_and_Recolonization.ipynb` | 20A attachment loss on the three kinds of orbit; 20B tolerance judged by attachment loss; 20C slow recolonization (r = 0.03) | 3B, 4A; S4A, S9 |
| `Experiment_21_Scope_of_Protection.ipynb` | 21A sets left out of the sample; 21B memory rate × recall interval; 21C damage threshold and rate; 21D slow recolonization; 21E treatment on detection without variable plaque; 21F entrapment cut-off | 2B; S4 |
| `Experiment_22_Non_Adapting_Host/` (Python scripts, run locally) | 22: host that does not adapt (α = 0); horizon check of the 21B cells with margin below 1.05 ([README](Experiment_22_Non_Adapting_Host/README.md)) | 4B |
| `Experiment_23_Debridement_on_Detection.ipynb` | 23A recurrent sites debrided on detection; 23B slow conversion under debridement; 23C recurrent state against the community rate; 23D experimental gingivitis | 3C–E; S5 |
| `Experiment_24_Damage_Law_and_Sensitized_Start.ipynb` | 24A damage laws; 24B prescribed residual sensitization; 24C re-instrumentation across the sample; 24D generated treatment history | 4C, 4E; S12–S15 |
| `Experiment_25_Reviewer_Checks.ipynb` | 25A treatment history under alternative damage laws; 25B recall interval at a fixed elapsed time; 25C partial subgingival debridement | 4C, 4D, 4F; S16 |
| `Experiment_32_Theory_Revision.ipynb` | 32, first Colab session: writes `x32.py` (as in `../scripts/x32.py` without part K), quick test, then parts F, E, A, D and B | see SI Table S2 |
| `Experiment_32_part2_GC.ipynb` | 32, second Colab session: writes the final `x32.py` (adds part K) and reruns parts G and C into the same export; part K was run outside Colab with the same script | see SI Table S2 |

Figures 1B–C and S11A are computed directly from the package.

**Dependencies between notebooks.** The first notebook was run top to bottom as one file and is kept whole; of its exports, only that of Experiment 6B is used here and archived. Experiments 15–25 install the `periomemory` package from this repository; Experiment 16 reads the Experiment 15 export, and Experiment 18 downloads the Experiment 14 export from `results/`. Experiments 18S–25 and 32 read earlier exports from the Google Drive folder in which they were run (`MyDrive/Biosemiotic_Perio`); to rerun them elsewhere, unpack the corresponding archives from `results/` into the working folder. Experiments 21, 23, 24 and 25 reuse the numerical tools of Experiment 18, copied into their first code cells.

**What differs from the notebooks as run.** Only the address from which the package and the Experiment 14 export are downloaded: the notebooks were run against the repository in which the model was first published, and now point to this one. The package is the same (`periomemory` 1.0.0). Titles and comments use the working terms of the time ("memory host" for the slowly adapting host, "entrapment" for persistent inflammation).

**Experiment 32.** The notebooks only write `x32.py` and run it, one part per process. `x32.py` does not use `periomemory`: it re-implements the paper's equations with numba and first reproduces archived values (`all_checks.csv`). The figure column gives the numbering of the manuscript of release 1.0.0; for the JTB manuscript, Supporting Information Table S2 maps each result to its experiments.
