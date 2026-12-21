"""Run the whole alignment check with r-tidyfinance in one go.

Runs the six steps in order: the cases in Python and in R and their
comparison, then the signatures in Python and in R and their
comparison. Both comparisons run to the end, and the script exits with
status 1 if either of them fails. Rscript is taken from the environment
variable RSCRIPT, from the PATH, or, on Windows, from the newest
installation under C:\\Program Files\\R.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def find_rscript():
    """Return the path of Rscript, or exit with a message."""
    if os.environ.get("RSCRIPT"):
        return os.environ["RSCRIPT"]
    on_path = shutil.which("Rscript")
    if on_path:
        return on_path
    installed = sorted(
        Path(r"C:\Program Files\R").glob(r"R-[0-9]*\bin\Rscript.exe"),
        key=lambda p: [int(x) for x in p.parts[-3][2:].split(".")],
    )
    if installed:
        return str(installed[-1])
    sys.exit(
        "Rscript not found. Add R to the PATH or set the environment "
        "variable RSCRIPT to the path of Rscript."
    )


def run(command):
    """Run one step and return True if it succeeded."""
    print(f"\n=== {' '.join(Path(c).name for c in command)}", flush=True)
    return subprocess.run(command, cwd=BASE).returncode == 0


rscript = find_rscript()
python = sys.executable

steps = [
    ("results", [python, "run_python.py"]),
    ("results", [rscript, "run_r.R"]),
    ("results", [python, "compare.py"]),
    ("signatures", [python, "signatures_python.py"]),
    ("signatures", [rscript, "signatures_r.R"]),
    ("signatures", [python, "compare_signatures.py"]),
]

failed = set()
for check, command in steps:
    # A check that already failed skips its remaining steps.
    if check in failed:
        continue
    if not run(command):
        failed.add(check)

for check in ("results", "signatures"):
    print(f"{check}: {'FAILED' if check in failed else 'OK'}")

sys.exit(1 if failed else 0)
