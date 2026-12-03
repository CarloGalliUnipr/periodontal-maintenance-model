# Periodontal maintenance model: recall cycles, host adaptation and attachment loss

Code, notebooks and exported data for:

> Galli C, Meleti M, Calciolari E. **Why do maintained periodontal sites progress? Recall cycles, host adaptation and attachment loss in a model of supportive periodontal therapy.** Submitted for publication, 2026.

The repository is the archived record of the paper. It holds the model as a Python package, the notebooks that ran every experiment, their exported data, the script that draws every figure, and ledgers that trace every number in the paper to its source. It is self-contained: nothing has to be fetched from elsewhere to rerun the experiments, redraw the figures or check the numbers. The model was first described in a companion study (Galli et al., submitted); the copy of the model package here is identical to the one used there.

> **Not a clinical tool.** The model is phenomenological and uncalibrated; its variables are dimensionless and the time mapping (one recall interval T = 60 ≈ 100 days) is illustrative. It does not support choosing recall intervals or predicting patient outcomes.

## Contents

| Folder | What it holds |
|---|---|
| `src/periomemory/` | Python package: the model (H, M, A, D), equilibria and folds, and the protocols (therapy, periodic plaque removal, reduced map, episodic activity) |
| `notebooks/` | The Google Colab notebooks that ran the experiments, outputs stripped, and the scripts of Experiment 22 ([index](notebooks/README.md)) |
| `results/` | The exported data of each experiment, unchanged, with checksums ([index](results/README.md)) |
| `scripts/` | The figure script, the data-preparation script and the numbers ledgers ([index](scripts/README.md)) |
| `tests/` | The package reproduces values exported by the notebooks; every ledger value is re-derived from the exports |

## The model

A single periodontal site with host inflammatory activity *H*, subgingival community activity *M*, adaptive response state *A* and attachment loss *D*, forced by supragingival plaque *u*, which regrows between recalls and is removed at each recall:

```
dH/dt = -H + F(M + u; θ0·e^(-A))
dM/dt = r·(-M + G(H) + γ·D·(c + (1 - c)·H))
dA/dt = ε·(A*(H) - A),        A*(H) = α·H - β·H²
dD/dt = δ·[H - hD]+ · (1 - D)

F(S; θ) = Sⁿ / (Sⁿ + θⁿ),     G(H) = H^q / (H^q + K^q)
```

The **slowly adapting host** follows *A\** at rate ε (memory time 1/ε; ε = 0.01 ≈ 5.5 months on the illustrative scale). The **instantly adapting host** sets *A* = *A\**(*H*) at all times; it shares every equilibrium and fold with the slowly adapting host, so any difference between the two under the same plaque is an effect of the timing of adaptation. A host that does not adapt (α = 0) serves as a further reference. Reference site: n = q = 4, K = 0.9, θ0 = 0.8, r = 1, α = 1. Integration: classical RK4, step 0.1. Subgingival debridement sets *M* to 0 (or reduces it by a fraction, Experiment 25C); the alternative damage laws of Experiments 24 and 25 are implemented in those notebooks.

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

# plaque peak tolerated under a recall interval of T = 60 (about three months), never-inflamed site
peaks = np.round(np.arange(0.30, 0.9001, 0.01), 3)
print(pm.ratchet_threshold(p, 0.01, False, 60.0, peaks, 67))    # slowly adapting host: 0.58
print(pm.ratchet_threshold(p, 0.1, True, 60.0, peaks, 20))      # instantly adapting host: 0.50

# delayed conversion at an unchanged plaque peak: conversion, first inflamed and first damaging recall
print(pm.ratchet(p, 0.01, False, 60.0, [0.58], 67))
```

## Reproducing the paper

**Simulations.** Every experiment was run in a Google Colab notebook in `notebooks/` (Python 3.13; versions in `requirements.txt` and in each export's `software_versions.txt`), except Experiment 22, which was run as two Python scripts. Each notebook writes its outputs to a folder named `…_EXPORT` and zips it; those zips are in `results/`, unchanged, with checksums in `results/SHA256SUMS.txt`. Each experiment checks itself against values exported by earlier ones (`all_checks.csv` in each export). To rerun one, open it in Colab (or Jupyter, skipping the Google Drive cell) and run all cells; several notebooks have a `FAST = True` switch for a smoke test. The full runs of Experiments 23–25 take several hours.

**Figures and numbers.**

```bash
pip install -e ".[notebooks]"
python -I scripts/prepare_figure_data.py figure_data
python -I scripts/make_figures.py figure_data figures                       # main Figs. 1-4, SI Figs. S1-S16
python -I scripts/build_ledger_main.py figure_data scripts/numbers_ledger_main.csv --check
```

Each figure is written as PDF, 600-dpi PNG and LZW TIFF, with the source data of every panel. The four `scripts/numbers_ledger_*.csv` files give every number quoted in the paper with the export and file it comes from; their builders re-derive them (`--check`).

## Citation

Please cite the paper and this repository (see `CITATION.cff`; GitHub shows a "Cite this repository" button). Each release is archived on Zenodo with its own DOI.

## Licence

Code and notebooks: MIT (see `LICENSE`). Exported data and ledgers: CC BY 4.0 (see `LICENSE-DATA.md`).
