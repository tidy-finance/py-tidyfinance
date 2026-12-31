"""Signature check, Python side: write the arguments and defaults of
every public function to signatures/python.csv.

Run this and signatures_r.R (in any order), then compare_signatures.py.
Uses the local py-tidyfinance (not the installed package).
"""

import csv
import inspect
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
# The repository root, so the local package is imported.
sys.path.insert(0, str(BASE.parents[1]))

import tidyfinance  # noqa: E402

OUT_DIR = BASE / "signatures"
OUT_DIR.mkdir(exist_ok=True)


def default_repr(value):
    """A readable representation of a default value."""
    if callable(value) and hasattr(value, "__name__"):
        return value.__name__
    return repr(value)


rows = []
for name in sorted(tidyfinance.__all__):
    fn = inspect.unwrap(getattr(tidyfinance, name))
    params = list(inspect.signature(fn).parameters.values())
    if not params:
        rows.append([name, "", "", "", ""])
        continue
    position = 0
    seen_dots = False
    for param in params:
        # *args and **kwargs correspond to R's '...'.
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            if seen_dots:
                continue
            seen_dots = True
            position += 1
            rows.append([name, position, "...", "FALSE", ""])
            continue
        position += 1
        has_default = param.default is not inspect.Parameter.empty
        rows.append(
            [
                name,
                position,
                param.name,
                "TRUE" if has_default else "FALSE",
                default_repr(param.default) if has_default else "",
            ]
        )

with open(OUT_DIR / "python.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["function", "position", "argument", "has_default", "default"]
    )
    writer.writerows(rows)

print(
    f"Wrote {len({r[0] for r in rows})} functions to {OUT_DIR / 'python.csv'}"
)
