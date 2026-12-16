# Exported results

Each archive is the `…_EXPORT` folder written by the notebook of the same name, unchanged (Experiment 22: the outputs of its two scripts, with a README). The archives of Experiments 23 and 24 were packed by Google Drive from the export folders rather than by the notebooks; their contents are the files the notebooks wrote. Inside each are the data tables (CSV), the parameters (`parameters.json`), the internal checks, a `README.txt` describing every file, and `software_versions.txt`. `SHA256SUMS.txt` lists checksums (`sha256sum -c SHA256SUMS.txt`). To unpack the archives in the layout read by the scripts, run `python -I ../scripts/prepare_figure_data.py`.

| Archive | Content |
|---|---|
| `Experiment_06B_Quasistatic_Hysteresis_Convergence_EXPORT.zip` | Ramp hysteresis converging to the equilibrium loop as the ramp slows |
| `Experiment_07_Reset_Ratchet_EXPORT.zip` | Periodic regrowth and removal: conversion thresholds, reduced map, latency scaling, validation against LSODA |
| `Experiment_09_Structural_Memory_EXPORT.zip` | Attachment loss: regime boundaries, natural history, treatment ladder |
| `Experiment_10_Daily_Home_Care_EXPORT.zip` | Daily brushing nested in recall against its daily mean |
| `Experiment_12_Episodic_Activity_EXPORT.zip` | Random plaque peaks, onset without therapy, treatment on detection |
| `Experiment_13_Resolving_Niche_EXPORT.zip` | Niche partly resolving with inflammation |
| `Experiment_14_Revision_EXPORT.zip` | 14A–14F, including the 300-set parameter sample (14E) and ratchet criteria (14C); `all_checks.csv` |
| `Experiment_15_Model_Revision_EXPORT.zip` | Input of Experiment 16 |
| `Experiment_16_Revision_Figures_EXPORT.zip` | Episodic activity with treatment on detection (`figures/` panel data) |
| `Experiment_18_Periodic_Forcing_EXPORT.zip` | 18A exact tolerated peak by recall interval and memory rate; 18B latency near the fold; 18C reduced map across 240 sampled sets; 18D margin map on the grid |
| `Experiment_18S_Patch_EXPORT.zip` | 18S1 reduced-map fold; 18S2 completed 18C and 18D tables; 18S3 orbits of the three patterns; 18S4 memory rate against recall interval |
| `Experiment_20_Damage_and_Recolonization_EXPORT.zip` | 20A attachment loss on the three kinds of orbit; 20B tolerance judged by attachment loss (240 sets, 242 grid points); 20C slow recolonization |
| `Experiment_21_Scope_of_Protection_EXPORT.zip` | 21A the 61 sets left out of the sample; 21B memory rate × recall interval; 21C damage threshold and rate; 21D slow recolonization; 21E treatment on detection without variable plaque; 21F entrapment cut-off |
| `Experiment_22_Non_Adapting_Host_EXPORT.zip` | Host that does not adapt (α = 0) on the 21B panel; horizon check of the 21B cells with margin < 1.05 |
| `Experiment_23_Debridement_on_Detection_EXPORT.zip` | 23A recurrent sites debrided on detection, per recall, both hosts and both community rates; 23B slow conversion under debridement; 23C recurrent state against the community rate; 23D experimental gingivitis |
| `Experiment_24_Damage_Law_and_Sensitized_Start_EXPORT.zip` | 24A five damage laws; 24B prescribed residual sensitization; 24C re-instrumentation across the sample; 24D generated treatment history (disease, therapy, recovery, maintenance) |
| `Experiment_25_Reviewer_Checks_EXPORT.zip` | 25A treatment history under three damage laws; 25B recall interval at a fixed elapsed time; 25C partial subgingival debridement |
| `Experiment_32_Theory_Revision_EXPORT.zip` | 32A recall spacing at a matched plaque profile; 32B asymptotic and finite-horizon damage thresholds (240 sets, 242 grid points, 12-set panel × memory rate × interval); 32C memory duration, never inflamed and after therapy; 32D averaged-map criteria; 32E 24C with a matched debridement schedule; 32F recall-number audit; 32G condition for the recurrent pattern (301 sets × 6 recolonization rates) |
| `Experiment_32K_EXPORT.zip` | 32K power-law damage laws (240 sets × 8 laws): damage margins and burden below tolerance |

Every check in the `all_checks.csv` files passes, with one exception reported in the Supporting Information: in Experiment 18A, the check that the leading multiplier is within 0.01 of 1 at every fold fails at ε = 0.3, T = 160 (1.19), where the fold is too sharp to resolve. That point is not used.

In Experiment 32 one check fails, also reported in the Supporting Information: part G counts 70 recurrent sets at r = 1 where 18S counts 35. G calls a set recurrent when its entrapment threshold exceeds its first-inflamed-recall threshold by more than 0.2%, and that threshold lies up to 1.4% below the 18S cycle fold, so 35 further sets get windows of 0.2–3.2%. The 35 sets of 18S are all included (windows 2.7–44.6%); a window above 5% gives 34 of 35.

**Experiment 32 archives.** `Experiment_32_Theory_Revision_EXPORT.zip` holds the export folder written on Google Drive by the two Colab sessions, with `README.txt` and `x32.py` added as the first notebook's last cell writes them; no data file was changed. It has no `software_versions.txt`: `run_settings.json` gives the numpy version, and the notebooks print numba, numpy, scipy and pandas versions. `Experiment_32K_EXPORT.zip` was regenerated on 16 December 2026 with the same `x32.py` (part K), because the export of the original part-K run was not archived; it reproduces the values in the ledger (`build_ledger_x32.py --check`).

The largest archive, Experiment 23, is 24.8 MiB, within GitHub's 25 MiB limit for files added through the browser.
