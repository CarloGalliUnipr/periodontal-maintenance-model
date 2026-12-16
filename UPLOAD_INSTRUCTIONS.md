# How to apply this update (release 1.1.0) — delete this file before uploading

This folder mirrors the repository `CarloGalliUnipr/periodontal-maintenance-model`. It holds only the files that are new or changed; nothing in the repository has to be deleted.

## Upload through the GitHub web page

1. Open the repository, press **Add file → Upload files**, and drag in the **contents** of this folder (not the folder itself), keeping its subfolders: `README.md`, `CITATION.cff`, `CHANGELOG.md`, `notebooks/`, `results/`, `scripts/`. Files with the same name replace the old ones.
2. Commit message: `Release 1.1.0: Experiment 32 and JTB submission`.
3. Check: `results/` now lists the two Experiment 32 archives (about 3 and 0.5 MB, under GitHub's 25 MB limit) and `scripts/` lists `x32.py`, `build_ledger_x32.py` and `numbers_ledger_x32.csv`.

## Files

| Path | New or changed |
|---|---|
| `README.md`, `CITATION.cff`, `CHANGELOG.md` | changed: JTB title and journal, release 1.1.0 |
| `notebooks/README.md` | changed: rows for the two Experiment 32 notebooks |
| `notebooks/Experiment_32_Theory_Revision.ipynb`, `notebooks/Experiment_32_part2_GC.ipynb` | new (outputs stripped) |
| `scripts/README.md` | changed: rows for `x32.py` and the x32 ledger |
| `scripts/x32.py`, `scripts/build_ledger_x32.py`, `scripts/numbers_ledger_x32.csv` | new |
| `results/README.md`, `results/SHA256SUMS.txt` | changed |
| `results/Experiment_32_Theory_Revision_EXPORT.zip`, `results/Experiment_32K_EXPORT.zip` | new |

## Release and DOI

1. **Releases → Draft a new release**, tag `v1.1.0`, title `1.1.0 — JTB submission`, paste the 1.1.0 entry of `CHANGELOG.md`.
2. If the repository is linked to Zenodo (it was for 1.0.0, if you enabled it then), Zenodo archives the release and gives it a version DOI; the concept DOI stays the same for all versions.
3. Put the repository URL and the Zenodo DOI into the manuscript's Data availability statement and into the cover letter, which both still read "[repository URL] ([Zenodo DOI])", and add the DOI to `CITATION.cff` (`doi:` field).
