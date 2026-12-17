# Scripts

| Script | What it does |
|---|---|
| `prepare_figure_data.py` | Unpacks the exports in `../results/` into the folder layout read by the other scripts (`e06b`, `e07`, … `e25`, `e32`, `e32K`) |
| `make_figures.py` | Main-text Figures 1–4 and Supporting-information Figures S1–S16, with the source data of every panel; the docstring lists the export behind each figure |
| `build_ledger_main.py` → `numbers_ledger_main.csv` | Every value quoted from Experiments 06B–22, and a few computed from the model |
| `build_ledger_x23.py` → `numbers_ledger_x23.csv` | Values from Experiment 23 |
| `build_ledger_x24.py` → `numbers_ledger_x24.csv` | Values from Experiment 24 |
| `build_ledger_x25.py` → `numbers_ledger_x25.csv` | Values from Experiment 25, the fixed-cohort margins of Experiment 24D and the detectability counts of Experiment 23A |
| `x32.py` | Experiment 32: the paper's equations re-implemented with numba; parts A–G and K (`X32_PARTS`), quick test with `X32_QUICK=1`; inputs: the Experiment 18S and 20 exports |
| `build_ledger_x32.py` → `numbers_ledger_x32.csv` | Values from Experiment 32 (parts A–G and K); reads the two Experiment 32 exports directly, without `prepare_figure_data.py` |
| `make_figures_theory.py`, `style_theory.py` | Figures of the J Theor Biol manuscript: main Figs. 1–6 and Supporting Information Figs. S2–S20, with the source data of every panel group; the docstring and `FIGURE_MAP` list the export behind each figure |
| `make_graphical_abstract_JTB.py` | Graphical abstract of the manuscript (13 cm, 600-dpi TIFF); reads `e32` and `e25` |
| `style.py` | Plotting style | (release 1.0.0 figures)

Each ledger row gives the value as printed, the export and file it comes from, and how it was derived. Every builder has a `--check` mode that re-derives each value and compares it with the ledger file; `../tests/test_ledgers.py` runs the first four; run `build_ledger_x32.py --check` as shown in the main README. The `section` column records the draft section in which each value was first used; the numbering of the Results changed between drafts, so use the key, not the section, to find a value.

## Redrawing the figures of release 1.0.0

`make_figures.py` draws the figures of the manuscript of release 1.0.0 (main Figures 1–4, SI Figures S1–S16), whose numbering differs from the JTB manuscript.

From the repository root, with the package installed (`pip install -e ".[notebooks]"`):

```bash
python -I scripts/prepare_figure_data.py figure_data
python -I scripts/make_figures.py figure_data figures            # all figures, or e.g. ... figures F3 S14
python -I scripts/build_ledger_main.py figure_data scripts/numbers_ledger_main.csv --check
```

Each figure is written as PDF, 600-dpi PNG and LZW-compressed TIFF, with one `_source.csv` per panel. Figures 1B–C and S11A are computed from the model with the `periomemory` package; every other panel is read from the exports. The run takes under a minute.

| Figure | Export |
|---|---|
| 1B, 1C, S11A | computed with `periomemory` 1.0.0 (1C also reads Experiment 18S) |
| 2A; S2B, S7, S8 | Experiment 18 (S7 also 18S) |
| 1C, 3A; S2C, S3 | Experiment 18S |
| 2B; S4 | Experiment 21 (S4A also 20) |
| 2C, 2D; S2A | Experiment 07 |
| 3B, 4A; S9 | Experiment 20 |
| 3C–E; S5 | Experiment 23 |
| 4B | Experiment 22 |
| 4C–F | Experiments 24 and 25 |
| S1 | Experiment 10 |
| S6 | Experiment 06B |
| S10 | Experiments 12 and 16 |
| S11 | Experiments 09 and 13 |
| S12–S15 | Experiment 24 (24A, 24B, 24D, 24C) |
| S16 | Experiment 25 |
