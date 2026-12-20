"""Run the bundled problem-set scripts end to end, headless."""
import os
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBLEM_SET = ROOT / "examples" / "problem_set"

# HW3 writes channel data that HW4 and HW6 read, so order matters.
ORDER = ["HW1", "HW3", "HW4", "HW6", "HW7", "HW2"]
SCRIPTS = [s for s in ORDER if (PROBLEM_SET / f"{s}.py").exists()]


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("problem_set")
    return d


@pytest.mark.slow
@pytest.mark.parametrize("name", SCRIPTS)
def test_problem_set_script_runs(name, workdir, monkeypatch):
    import matplotlib.pyplot as plt

    orig_figure = plt.figure
    monkeypatch.setattr(plt, "figure", lambda *a, **k: orig_figure(*a, **{x: y for x, y in k.items() if x != "dpi"}))
    monkeypatch.chdir(workdir)
    monkeypatch.setattr(sys, "argv", [name])
    runpy.run_path(str(PROBLEM_SET / f"{name}.py"), run_name="__main__")
