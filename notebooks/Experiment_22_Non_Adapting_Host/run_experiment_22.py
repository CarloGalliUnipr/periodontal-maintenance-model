"""Rerun Experiment 22 from the repository alone.

alpha0.py and horizon3.py reuse two code cells of notebooks/Experiment_21_Scope_of_Protection.ipynb: cell 4 (the core
of Experiment 18: period-map continuation, sim_threshold) and cell 5 (damage_threshold). This script copies those two
cells into a temporary folder, unpacks the exports the scripts read (Experiments 18S and 21) and runs the scripts.

Usage, from the repository root, with the package installed (pip install -e .):
    python -I notebooks/Experiment_22_Non_Adapting_Host/run_experiment_22.py OUT_DIR [alpha0] [horizon3] [--T 60]

alpha0 takes about 25 minutes on one core; horizon3 longer (its T = 10 cells run 1,500 recall intervals).
--T restricts horizon3 to one recall interval (for a quick check, e.g. --T 60: one cell).
The archived outputs are in results/Experiment_22_Non_Adapting_Host_EXPORT.zip.
"""
import json
import os
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NB21 = os.path.join(ROOT, "notebooks", "Experiment_21_Scope_of_Protection.ipynb")
EXPORTS = ["Experiment_18S_Patch_EXPORT.zip", "Experiment_21_Scope_of_Protection_EXPORT.zip"]


def cell(nb, i):
    return "".join(nb["cells"][i]["source"])


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    out = os.path.abspath(args[0]); os.makedirs(out, exist_ok=True)
    which = [a for a in args[1:] if a in ("alpha0", "horizon3")] or ["alpha0", "horizon3"]
    T = args[args.index("--T") + 1] if "--T" in args else None
    nb = json.load(open(NB21, encoding="utf-8"))
    core, damage = cell(nb, 4), cell(nb, 5)
    assert "def sim_threshold" in core and "def periodic_low" in core, "cell 4 of Experiment 21 is not the Experiment 18 core"
    assert "def damage_threshold" in damage and "def rep(" in damage, "cell 5 of Experiment 21 is not the damage cell"
    with tempfile.TemporaryDirectory() as tmp:
        cpath, dpath = os.path.join(tmp, "02_core.py"), os.path.join(tmp, "03_damage.py")
        open(cpath, "w", encoding="utf-8").write(core)
        open(dpath, "w", encoding="utf-8").write(damage)
        data = os.path.join(tmp, "data")
        for z in EXPORTS:
            with zipfile.ZipFile(os.path.join(ROOT, "results", z)) as zz:
                zz.extractall(data)
        for name in which:
            cmd = [sys.executable, "-I", os.path.join(HERE, f"{name}.py"), data,
                   os.path.join(out, "alpha0_panel.csv" if name == "alpha0" else "horizon3_low_cells.csv"), cpath, dpath]
            if name == "horizon3" and T:
                cmd.append(T)
            print("running", " ".join(os.path.basename(c) for c in cmd[2:3]), flush=True)
            subprocess.run(cmd, check=True)
    print("outputs in", out)


if __name__ == "__main__":
    main()
