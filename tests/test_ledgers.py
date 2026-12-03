"""Every number in the four ledgers is re-derived from the archived exports in results/.

Unpacks the exports with scripts/prepare_figure_data.py into a temporary folder and runs each
build_ledger_*.py script with --check against the ledger file in scripts/. Skipped if an export is missing.
Takes about a minute.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
LEDGERS = ["main", "x23", "x24", "x25"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("figure_data")
    r = subprocess.run([sys.executable, "-I", os.path.join(SCRIPTS, "prepare_figure_data.py"), str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("exports missing from results/:\n" + r.stdout)
    return str(out)


@pytest.mark.parametrize("name", LEDGERS)
def test_ledger_reproduces(data, name):
    r = subprocess.run([sys.executable, "-I", os.path.join(SCRIPTS, f"build_ledger_{name}.py"), data,
                        os.path.join(SCRIPTS, f"numbers_ledger_{name}.csv"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
