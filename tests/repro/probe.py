"""Use a fresh destination, preserving the commands and failure records."""

import subprocess
import sys
import tempfile
from pathlib import Path

suite, binary = sys.argv[1:]
base = Path(__file__).resolve().parents[1] / "p0"
out = Path(tempfile.mkdtemp(dir=Path.cwd(), prefix=suite + "-")) / "results"
print("Test output", out, flush=True)
cmd = {
    "eligibility": [base / "test_eligibility.py", out, "--solver", binary],
    "publication": [base / "atlas_repair/probe.py", out, binary],
}
subprocess.run([sys.executable, "-B", *cmd[suite]], check=True)
