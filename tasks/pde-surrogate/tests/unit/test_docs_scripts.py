"""Check that the documented Python tools can show their command-line help."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _referenced_scripts():
    """Every .py a committed document tells a reader to run, resolved to a path in this task."""
    docs = [ROOT / "README.md", ROOT / "environment" / "data" / "MATERIALIZE.md", ROOT / "tests" / "README.md", ROOT / "tests" / "OPERATOR.md"]
    docs += list((ROOT / "environment").rglob("README.md"))
    found = set()
    for d in docs:
        if not d.exists():
            continue
        for m in re.finditer(r"python3\s+([A-Za-z0-9_./-]+\.py)", d.read_text()):
            raw = m.group(1).split("/")[-1]
            hits = [q for q in ROOT.rglob(raw) if "__pycache__" not in str(q)]
            found.update(hits)
    return found


# Include data entry points and all documented commands. Libraries are exercised by their callers.
SCRIPTS = sorted({*(p for p in (ROOT / "environment" / "data").rglob("*.py") if "__main__" in p.read_text()),
                  *_referenced_scripts()})


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_responds_to_help(script):
    """--help must work without any data present: it is how a reader discovers the inputs."""
    out = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, f"{script.name} --help failed:\n{out.stderr[-800:]}"
    assert "usage:" in out.stdout.lower()
