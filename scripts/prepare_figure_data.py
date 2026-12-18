"""Unpack the archived exports in ../results into the folder layout read by the figure and ledger scripts.

Usage: python -I prepare_figure_data.py [data folder]      (default: ./figure_data)

Creates <data folder>/e06b, e07, e09, e10, e12, e13, e14, e16, e18, e18s, e20, e21, e22, e23, e24, e25, e32, e32K, e33, each holding the
contents of one export, as expected by make_figures.py, make_figures_theory.py and the build_ledger_*.py scripts.
The archives are not modified.
"""
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
EXPORTS = {
    "e06b": "Experiment_06B_Quasistatic_Hysteresis_Convergence_EXPORT.zip",
    "e07": "Experiment_07_Reset_Ratchet_EXPORT.zip",
    "e09": "Experiment_09_Structural_Memory_EXPORT.zip",
    "e10": "Experiment_10_Daily_Home_Care_EXPORT.zip",
    "e12": "Experiment_12_Episodic_Activity_EXPORT.zip",
    "e13": "Experiment_13_Resolving_Niche_EXPORT.zip",
    "e14": "Experiment_14_Revision_EXPORT.zip",
    "e16": "Experiment_16_Revision_Figures_EXPORT.zip",
    "e18": "Experiment_18_Periodic_Forcing_EXPORT.zip",
    "e18s": "Experiment_18S_Patch_EXPORT.zip",
    "e20": "Experiment_20_Damage_and_Recolonization_EXPORT.zip",
    "e21": "Experiment_21_Scope_of_Protection_EXPORT.zip",
    "e22": "Experiment_22_Non_Adapting_Host_EXPORT.zip",
    "e23": "Experiment_23_Debridement_on_Detection_EXPORT.zip",
    "e24": "Experiment_24_Damage_Law_and_Sensitized_Start_EXPORT.zip",
    "e25": "Experiment_25_Reviewer_Checks_EXPORT.zip",
    "e32": "Experiment_32_Theory_Revision_EXPORT.zip",
    "e32K": "Experiment_32K_EXPORT.zip",
    "e33": "Experiment_33_Review_Checks_EXPORT.zip",
}


def unpack(archive, target):
    """Extract `archive` so that its files sit directly in `target`, whether or not the archive
    wraps them in a single top-level folder."""
    tmp = target + "_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(target, ignore_errors=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
    entries = os.listdir(tmp)
    inner = os.path.join(tmp, entries[0]) if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])) else tmp
    shutil.move(inner, target)
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "figure_data")
    os.makedirs(out, exist_ok=True)
    missing = []
    for key, name in EXPORTS.items():
        path = os.path.join(RESULTS, name)
        if not os.path.exists(path):
            missing.append(name); continue
        unpack(path, os.path.join(out, key))
        print(f"{key:5s} <- {name}")
    for name in missing:
        print("MISSING", name)
    print("figure data in", out)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
