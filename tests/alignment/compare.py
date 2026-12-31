"""Alignment check, step 3: compare the Python and R results case by case.

Run after run_python.py and run_r.R. Prints one line per case and the
details of every difference.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

BASE = Path(__file__).resolve().parent
PY = BASE / "results" / "python"
R = BASE / "results" / "r"
TOL = 1e-8

KEYS = {
    "fama_macbeth_nw": ["factor"],
    "fama_macbeth_iid": ["factor"],
    "join_lagged_ff": ["permno", "date"],
    "join_lagged_window": ["permno", "date"],
    "add_lagged_window": ["permno", "date"],
    "add_lagged_ff": ["permno", "date"],
}
PORTFOLIO_KEYS = ["portfolio", "date"]


def read(path):
    data = pl.read_parquet(path, use_pyarrow=True)
    # R returns integer portfolios and permnos, Python floats and Int32.
    return data.with_columns(
        [
            pl.col(c).cast(pl.Float64)
            for c, dtype in data.schema.items()
            if dtype.is_numeric()
        ]
    )


def compare(name):
    py_path, r_path = PY / f"{name}.parquet", R / f"{name}.parquet"
    if not py_path.exists() or not r_path.exists():
        missing = [p.parent.name for p in (py_path, r_path) if not p.exists()]
        return "MISSING", f"no result from {', '.join(missing)}"

    py, r = read(py_path), read(r_path)
    keys = KEYS.get(name, PORTFOLIO_KEYS)

    if set(py.columns) != set(r.columns):
        return "FAIL", (
            f"columns differ: Python only {sorted(set(py.columns) - set(r.columns))}, "
            f"R only {sorted(set(r.columns) - set(py.columns))}"
        )

    joined = py.join(r, on=keys, how="full", suffix="_r", coalesce=True)
    value_cols = [c for c in py.columns if c not in keys]
    issues = []

    if py.height != r.height:
        issues.append(f"rows: Python {py.height}, R {r.height}")

    for c in value_cols:
        a = joined.get_column(c).to_numpy().astype(float)
        b = joined.get_column(f"{c}_r").to_numpy().astype(float)
        both_missing = np.isnan(a) & np.isnan(b)
        one_missing = np.isnan(a) ^ np.isnan(b)
        diff = np.abs(a - b)
        diff[both_missing | one_missing] = 0
        n_diff = int((diff > TOL).sum())
        if one_missing.any() or n_diff:
            issues.append(
                f"{c}: {int(one_missing.sum())} missing on one side only, "
                f"{n_diff} values differ (max abs diff {diff.max():.2e})"
            )

    if issues:
        return "FAIL", "; ".join(issues)
    return "OK", f"{py.height} rows"


names = sorted(
    {p.stem for p in PY.glob("*.parquet")}
    | {p.stem for p in R.glob("*.parquet")}
)
results = [(name, *compare(name)) for name in names]

width = max(len(n) for n, _, _ in results)
for name, status, detail in results:
    print(f"{name:<{width}}  {status:<7}  {detail}")

n_ok = sum(status == "OK" for _, status, _ in results)
print(f"\n{n_ok} of {len(results)} cases aligned.")

# A failing exit code marks the check as failed in CI.
sys.exit(0 if results and n_ok == len(results) else 1)
