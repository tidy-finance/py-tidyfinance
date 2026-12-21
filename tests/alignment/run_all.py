"""Run the whole alignment check with r-tidyfinance in one go.

Runs the six steps in order: the cases in Python and in R and their
comparison, then the signatures in Python and in R and their
comparison. Both comparisons run to the end, and the script exits with
status 1 if either of them fails. A short Markdown summary goes to
results/summary.md, which the workflow posts on the pull request.

Rscript is taken from the environment variable RSCRIPT, from the PATH,
or, on Windows, from the newest installation under C:\\Program Files\\R.
The environment variable R_TIDYFINANCE_VERSION names the compared
release in the summary.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SUMMARY = BASE / "results" / "summary.md"

# The Windows console cannot show every character R prints (e.g. the
# info sign of cli), so these are replaced instead of raising an error.
sys.stdout.reconfigure(errors="replace")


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
    """Run one step, show its output, and return (succeeded, output)."""
    print(f"\n=== {' '.join(Path(c).name for c in command)}", flush=True)
    # R on Windows may not write UTF-8, so undecodable bytes are replaced.
    result = subprocess.run(
        command,
        cwd=BASE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = result.stdout + result.stderr
    print(output, end="", flush=True)
    return result.returncode == 0, output


def last_line(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


rscript = find_rscript()
python = sys.executable

checks = {
    "Results": [
        [python, "run_python.py"],
        [rscript, "run_r.R"],
        [python, "compare.py"],
    ],
    "Signatures": [
        [python, "signatures_python.py"],
        [rscript, "signatures_r.R"],
        [python, "compare_signatures.py"],
    ],
}

rows = []
details = []
for check, commands in checks.items():
    for command in commands:
        ok, output = run(command)
        # A failed step skips the remaining steps of its check.
        if not ok:
            break
    step = Path(command[-1]).name
    if ok:
        status = "OK"
        message = last_line(output)
    elif step.startswith("compare"):
        status = "FAILED"
        message = last_line(output)
    else:
        status = "FAILED"
        message = f"{step} failed"
    # Drop the local path of the signature details.
    message = message.split(" Details:")[0]
    rows.append(f"| {check} | {status} | {message} |")
    details.append(
        f"<details><summary>{check}: output of {step}</summary>\n\n"
        f"```\n{output.strip()}\n```\n\n</details>"
    )

version = os.environ.get("R_TIDYFINANCE_VERSION", "local")
summary = "\n".join(
    [
        f"## Alignment with r-tidyfinance {version}",
        "",
        "| Check | Status | Summary |",
        "| --- | --- | --- |",
        *rows,
        "",
        *details,
        "",
    ]
)
SUMMARY.parent.mkdir(parents=True, exist_ok=True)
SUMMARY.write_text(summary, encoding="utf-8")

print()
for row in rows:
    print(row)

sys.exit(0 if all("| OK |" in row for row in rows) else 1)
