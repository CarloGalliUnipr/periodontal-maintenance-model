# Periodontal maintenance model: slow host sensitization, recall cycles and attachment loss
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25309501.svg)](https://doi.org/10.5281/zenodo.25309501)

Code, notebooks and exported data for:

> Galli C, Colangelo MT, Rossetti S, Meleti M, Calciolari E. **Slow sensitization could spare a healthy periodontal site but harm a healing one.**

The repository is the archived record of the paper. It holds the model as a Python package, the notebooks and scripts that ran every computational experiment, their exported data, and ledgers that trace every number in the paper to the export and file it comes from. Nothing has to be fetched from elsewhere to rerun the experiments or check the numbers.

> **Not a clinical tool.** The model is phenomenological and uncalibrated; its variables are dimensionless and the time mapping (one recall interval T = 60 ≈ 100 days) is illustrative. It does not support choosing recall intervals or predicting patient outcomes.

## Contents

| Folder | What it holds |
|---|---|
| `src/periomemory/` | Python package: the model (H, M, A, D), equilibria and folds, and the protocols (therapy, periodic plaque removal, reduced map, episodic activity), used by Experiments 06B–25 |
| `notebooks/` | The Google Colab notebooks that ran the experiments, outputs stripped, and the scripts of Experiment 22 ([index](notebooks/README.md)) |
| `results/` | The exported data of each experiment, with checksums ([index](results/README.md)) |
| `scripts/` | `x32.py` (Experiment 32, self-contained), the numbers ledgers and their builders, the figure script of the paper (`make_figures_theory.py`) and of the graphical abstract ([index](scripts/README.md)) |
| `tests/` | The package reproduces values exported by the notebooks; ledger values are re-derived from the exports |

## The model

A single periodontal site with host inflammatory activity *H*, subgingival community activity *M*, response state *A* and attachment loss *D*, forced by supragingival plaque *u*, which regrows between recalls, *u* = *u*max(1 − e^(−kτ)) with τ the time since the last recall, and is removed at each recall:

```
dH/dt = -H + F(M + u; θ0·e^(-A))
dM/dt = r·(-M + G(H) + γ·D)
dA/dt = ε·(α·H - A)
dD/dt = δ·[H - hD]+ · (1 - D)

F(S; θ) = Sⁿ / (Sⁿ + θⁿ),     G(H) = H^q / (H^q + K^q)
```

The **slowly adapting host** follows α*H* at rate ε (memory time 1/ε; ε = 0.01 ≈ 5.5 months on the illustrative scale). The **instantly adapting host** sets *A* = α*H* at all times; it shares every equilibrium and fold with the slowly adapting host, so any difference between the two under the same plaque is an effect of the timing of sensitization. A host that does not adapt (α = 0) is a further reference. Reference site: n = q = 4, K = 0.9, θ0 = 0.8, r = 1, α = 1, γ = 0.8, hD = 0.8. Integration: classical RK4, step 0.1, plaque evaluated at the stage points and removed at step boundaries.

The package implements a slightly more general form (A\*(H) = αH − βH², and a niche term γD(c + (1 − c)H)); the paper's equations are its default case, β = 0 and c = 1. Experiment 32 (`scripts/x32.py`) re-implements the paper's equations directly with numba, and reproduces the earlier exports before it computes anything new (`all_checks.csv`).

## Quick start

```bash
git clone https://github.com/CarloGalliUnipr/periodontal-maintenance-model.git
cd periodontal-maintenance-model
pip install -e ".[test]"
pytest                       # about a minute; the ledger test needs every export in results/
```

```python
import numpy as np
import periomemory as pm

p = pm.REFERENCE
print(pm.folds(p))                       # (H_up, u_up, H_down, u_down) under constant plaque

# plaque peak tolerated under a recall interval of T = 60, never-inflamed site
peaks = np.round(np.arange(0.30, 0.9001, 0.01), 3)
print(pm.ratchet_threshold(p, 0.01, False, 60.0, peaks, 67))    # slowly adapting host: 0.58
print(pm.ratchet_threshold(p, 0.1, True, 60.0, peaks, 20))      # instantly adapting host: 0.50
```

## Which experiments the paper uses

Supporting Information Table S2 lists the experiments behind each result: 06B, 07, 10, 12, 14, 16, 18, 18S, 20, 21, 22, 23, 24, 25 and 32 (parts A–G and K). Experiments 06B–25 ran on the `periomemory` package; Experiment 32 ran with `scripts/x32.py`. The archive also keeps Experiments 09, 13 and 15 from the first release: 15 is an input of 16, and 09 and 13 are not used in this paper.

## Reproducing the paper

**Simulations.** Experiments 06B–25 were run in the Google Colab notebooks in `notebooks/` (Python 3.13; versions in `requirements.txt` and in each export's `software_versions.txt`), except Experiment 22, run as two Python scripts. Experiment 32 was run in Colab with `scripts/x32.py` (numpy + numba), in two sessions (parts F, E, A, D, B; then G and C), and part K was run separately with the same script; the notebooks of both Colab sessions are in `notebooks/`. To rerun a part of Experiment 32 anywhere:

```bash
pip install numpy pandas scipy numba
mkdir x32_in && cp results/Experiment_18S_Patch_EXPORT.zip results/Experiment_20_Damage_and_Recolonization_EXPORT.zip x32_in/
X32_PARTS=K X32_IN=x32_in X32_OUT=x32_out python -I scripts/x32.py      # X32_QUICK=1 for a test run of a few minutes
```

Every export holds `all_checks.csv`, which compares the run with values exported by earlier experiments.

**Figures.** `scripts/make_figures_theory.py` redraws main Figures 1–6 and Supporting Information Figures S2–S20 from the exports (Fig. S1 is the figure inside the Experiment 10 export), and `scripts/make_graphical_abstract_JTB.py` the graphical abstract:

```bash
pip install numpy pandas scipy matplotlib
python -I scripts/prepare_figure_data.py figure_data            # unpacks every export in results/
python -I scripts/make_figures_theory.py figure_data figures    # all figures, or e.g. ... figures F5 S16
python -I scripts/make_graphical_abstract_JTB.py figure_data graphical_abstract.tiff
```

Each figure is written as PDF and 400-dpi PNG, with one source-data CSV per panel group in `figures/source_data/`. Figures 1B–C are recomputed from the model equations with the integration step of Experiment 32; every other panel reads an export. The run takes under a minute.

**Numbers.** Each `scripts/numbers_ledger_*.csv` gives every number quoted in the paper with the export and file it comes from; the builders re-derive them. For Experiment 32:

```bash
unzip -q results/Experiment_32_Theory_Revision_EXPORT.zip -d x32 && unzip -q results/Experiment_32K_EXPORT.zip -d x32
python -I scripts/build_ledger_x32.py x32/Experiment_32_Theory_Revision_EXPORT x32/Experiment_32K_EXPORT scripts/numbers_ledger_x32.csv --check
```

## Citation

Please cite the paper and this repository (see `CITATION.cff`; GitHub shows a "Cite this repository" button). Each release is archived on Zenodo with its own DOI.

## Licence

Code and notebooks: MIT (see `LICENSE`). Exported data and ledgers: CC BY 4.0 (see `LICENSE-DATA.md`).
