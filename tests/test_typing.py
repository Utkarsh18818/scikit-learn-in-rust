"""Check consumers against the installed package, including its Python minimum."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("python_version", ["3.10", "3.12"])
def test_ridge_downstream_types(tmp_path, python_version):
    fixture = Path(__file__).parent / "typing" / "ridge.py"
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "--no-incremental",
         "--follow-imports=silent", "--ignore-missing-imports",
         "--python-version", python_version, str(fixture)],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
