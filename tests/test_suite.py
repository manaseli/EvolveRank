"""Run standalone script tests as pytest subprocesses."""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = [
    "test_smoke.py",
    "test_simulation.py",
    "test_davidson_sparse.py",
    "test_vote_weight.py",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_script(script):
    path = Path(__file__).parent / script
    proc = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"{script} exited {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
