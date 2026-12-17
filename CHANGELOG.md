# Changelog

## 1.1.1 — 2026-12-17

- `scripts/make_figures_theory.py` and `scripts/style_theory.py`: the script that draws main Figures 1–6 and Supporting Information Figures S2–S20 of the manuscript from the exports, with source data per panel. Run on the archived exports it reproduces the submitted figures (identical images for 21 of 25 figures; in the other four, under 0.11% of pixels differ, from anti-aliasing and the regenerated Experiment 32K export).
- `scripts/make_graphical_abstract_JTB.py`: the graphical abstract (schematic curves; the three percentages are computed from Experiments 32C and 25A).
- `scripts/prepare_figure_data.py` also unpacks the two Experiment 32 exports (`e32`, `e32K`).
- Manuscript retitled "Slow sensitization could spare a healthy periodontal site but harm a healing one", with five authors (Galli, Colangelo, Rossetti, Meleti, Calciolari): README and CITATION.cff updated. No model code, notebook or export changed.

## 1.1.0 — 2026-12-16

Release accompanying the submission of *When would slow host sensitization limit attachment loss? A model of periodontal maintenance* (Galli, Meleti, Calciolari) to the *Journal of Theoretical Biology*. The paper is the revised and retitled version of the manuscript of release 1.0.0.

- Experiment 32 (theory revision): `scripts/x32.py`, a self-contained re-implementation of the paper's equations (numpy + numba) that first reproduces archived values of Experiments 18S, 20, 23, 24 and 25, then runs parts A (recall spacing at a matched plaque profile), B (asymptotic damage threshold), C (memory duration), D (averaged map of the response state), E (24C with a matched debridement schedule), F (recall-number audit), G (condition for the recurrent pattern) and K (power-law damage laws).
- The two Colab notebooks that ran parts F, E, A, D, B and then G, C (`notebooks/Experiment_32_*.ipynb`), outputs stripped.
- Exports: `results/Experiment_32_Theory_Revision_EXPORT.zip` (parts A–G) and `results/Experiment_32K_EXPORT.zip` (part K).
- `scripts/numbers_ledger_x32.csv` and its builder `scripts/build_ledger_x32.py`, which re-derives every ledger value from the two exports (`--check`).
- README and CITATION.cff updated to the new title and journal. `periomemory` is unchanged (1.0.0); nothing in the exports of release 1.0.0 has changed.

## 1.0.0 — 2026-12-03

First release, accompanying the submission of *Why do maintained periodontal sites progress? Recall cycles, host adaptation and attachment loss in a model of supportive periodontal therapy* (Galli, Meleti, Calciolari).

- `periomemory` 1.0.0: the model package used by every experiment (identical to the version first published with the companion study; only the module docstring differs).
- Notebooks and exports of Experiments 06B, 07, 09, 10, 12, 13, 14, 15, 16, 18, 18S, 20, 21, 23, 24 and 25; the scripts and outputs of Experiment 22.
- `scripts/make_figures.py` (main Figures 1–4, SI Figures S1–S16), `scripts/prepare_figure_data.py`, and four ledger builders with the ledgers they write.
- Tests: the package reproduces values exported by Experiments 07, 09 and 14; every ledger value is re-derived from the exports.
- In the notebooks, the addresses of the package and of the Experiment 14 export point to this repository; nothing else differs from the notebooks as run.
