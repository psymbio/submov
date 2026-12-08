"""The scripts in ``examples/`` run, print what the README says and save their figure."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

EXPECTED = {
    "01_single_movement": ["fitting error:", "recovered"],
    "02_long_recording": ["9 submovements found (9 in the recording)", "unexplained signal:"],
    "03_half_cycle": [" 1    2.30 %", " 2    0.30 %"],
}


@pytest.mark.skipif(not EXAMPLES.is_dir(), reason="the examples folder is not part of this installation")
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_runs_and_saves_its_figure(name, tmp_path):
    completed = subprocess.run(
        [sys.executable, str(EXAMPLES / f"{name}.py"), "--no-show", "--output", str(tmp_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    for text in EXPECTED[name]:
        assert text in completed.stdout
    figure = tmp_path / f"{name}.png"
    assert figure.exists() and figure.stat().st_size > 20_000


def test_every_example_is_covered():
    scripts = {path.stem for path in EXAMPLES.glob("[0-9]*.py")} if EXAMPLES.is_dir() else set(EXPECTED)
    assert scripts == set(EXPECTED)
