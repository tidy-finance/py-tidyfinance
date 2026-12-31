"""Signature check, step 3: compare the arguments of the R and Python
functions.

Run after signatures_r.R and signatures_python.py. Prints the
differences per function and writes them to
signatures/differences.csv. Translations between the languages (NULL
and None, TRUE and True, c("a", "b") and ("a", "b"), '...' and
*args/**kwargs) are not reported as differences.
"""

import ast
import csv
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SIG = BASE / "signatures"

# Functions that exist in only one package on purpose.
PYTHON_ONLY = {"get_backend", "set_backend"}

# Intended differences, as (function, argument) with the reason. They
# are listed separately, so a run reports only new differences.
DEPRECATED = "deprecated argument: lifecycle::deprecated() in R, None in Python"
REQUIRED = (
    "required, but follows arguments with defaults: None in Python, "
    "with an explicit error when missing"
)
KNOWN = {
    ("download_data", "type"): DEPRECATED,
    ("download_data_factors_ff", "type"): DEPRECATED,
    ("download_data_factors_q", "type"): DEPRECATED,
    ("download_data_huggingface", "type"): DEPRECATED,
    ("download_data_macro_predictors", "type"): DEPRECATED,
    ("download_data_wrds", "type"): DEPRECATED,
    ("download_data_wrds_compustat", "type"): DEPRECATED,
    ("download_data_wrds_compustat", "only_us"): DEPRECATED,
    ("download_data_wrds_crsp", "type"): DEPRECATED,
    ("compute_portfolio_returns", "breakpoint_options_main"): REQUIRED,
    ("portfolio_sort_options", "breakpoint_options_main"): REQUIRED,
    ("implement_portfolio_sort", "portfolio_sort_options"): REQUIRED,
    ("add_lagged_columns", "max_lag"): (
        "defaults to lag: an R default can refer to another argument, "
        "Python uses None and sets it to lag"
    ),
    ("compute_rolling_value", "min_obs"): (
        "defaults to periods: an R default can refer to another argument, "
        "Python uses None and sets it to periods"
    ),
    ("compute_rolling_value", ".f"): (
        "Python names cannot start with a dot: '.f' in R, 'f' in Python"
    ),
    ("compute_rolling_value", "f"): (
        "Python names cannot start with a dot: '.f' in R, 'f' in Python"
    ),
    ("download_data_pastor_stambaugh", "url"): (
        "same URL; R builds it with paste0()"
    ),
    ("download_data_epu", "url"): ("same URL; R builds it with paste0()"),
    ("download_data_ludvigson", "page_url"): (
        "same URL; R builds it with paste0()"
    ),
}


def read(path):
    """Read a signature file into {function: [(argument, default), ...]}.

    The default is None when the argument has no default."""
    functions = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            args = functions.setdefault(row["function"], [])
            if not row["argument"]:
                continue
            has_default = row["has_default"].upper() == "TRUE"
            args.append(
                (row["argument"], row["default"] if has_default else None)
            )
    return functions


_MISSING = object()


def canonical(value):
    """Turn a list or tuple of one element into that element, and lists
    into tuples, so R's c(...) and Python's lists compare equal."""
    if isinstance(value, (list, tuple)):
        items = tuple(canonical(v) for v in value)
        return items[0] if len(items) == 1 else items
    return value


def parse_python(text):
    try:
        return canonical(ast.literal_eval(text))
    except (ValueError, SyntaxError):
        return text.strip()


def parse_r(text):
    """Translate an R default into a Python value where possible."""
    t = text.strip()
    t = re.sub(r"\bTRUE\b", "True", t)
    t = re.sub(r"\bFALSE\b", "False", t)
    t = re.sub(r"\bNULL\b", "None", t)
    t = re.sub(r"\bNA(_integer_|_real_|_character_)?\b", "None", t)
    t = re.sub(r"\b(\d+)L\b", r"\1", t)
    t = re.sub(r"^c\(", "(", t)
    if t == "()":
        return None
    try:
        return canonical(ast.literal_eval(t))
    except (ValueError, SyntaxError):
        return text.strip()


def same_default(r_default, py_default):
    if r_default is None or py_default is None:
        return r_default is None and py_default is None
    r_value, py_value = parse_r(r_default), parse_python(py_default)
    if r_value == py_value:
        return True
    # R's match.arg() convention: c("a", "b") as default means "a".
    if isinstance(r_value, tuple) and r_value and r_value[0] == py_value:
        return True
    return False


r_sigs = read(SIG / "r.csv")
py_sigs = read(SIG / "python.csv")

differences = []


def add(function, argument, kind, r_side, py_side):
    differences.append([function, argument, kind, r_side, py_side])


for name in sorted(set(r_sigs) - set(py_sigs)):
    add(name, "", "function only in R", "exported", "")
for name in sorted(set(py_sigs) - set(r_sigs) - PYTHON_ONLY):
    add(name, "", "function only in Python", "", "public")

for name in sorted(set(r_sigs) & set(py_sigs)):
    r_args = dict(r_sigs[name])
    py_args = dict(py_sigs[name])

    for arg in [a for a, _ in r_sigs[name] if a not in py_args]:
        add(name, arg, "argument only in R", r_args[arg] or "(required)", "")
    for arg in [a for a, _ in py_sigs[name] if a not in r_args]:
        add(
            name,
            arg,
            "argument only in Python",
            "",
            py_args[arg] or "(required)",
        )

    r_order = [a for a, _ in r_sigs[name] if a in py_args and a != "..."]
    py_order = [a for a, _ in py_sigs[name] if a in r_args and a != "..."]
    if r_order != py_order:
        add(name, "", "order", ", ".join(r_order), ", ".join(py_order))

    for arg in r_order:
        r_default, py_default = r_args[arg], py_args[arg]
        if r_default is None and py_default is not None:
            add(
                name,
                arg,
                "required in R, optional in Python",
                "(required)",
                py_default,
            )
        elif r_default is not None and py_default is None:
            add(
                name,
                arg,
                "optional in R, required in Python",
                r_default,
                "(required)",
            )
        elif not same_default(r_default, py_default):
            add(name, arg, "default", r_default, py_default)

known = [d for d in differences if (d[0], d[1]) in KNOWN]
new = [d for d in differences if (d[0], d[1]) not in KNOWN]

with open(SIG / "differences.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["function", "argument", "difference", "r", "python", "known_reason"]
    )
    for d in differences:
        writer.writerow(d + [KNOWN.get((d[0], d[1]), "")])


def show(rows):
    current = None
    for function, argument, kind, r_side, py_side in rows:
        if function != current:
            print(f"\n{function}")
            current = function
        label = f"  {kind}" + (f" '{argument}'" if argument else "")
        print(f"{label}: R {r_side or '-'} | Python {py_side or '-'}")


n_functions = len(set(r_sigs) & set(py_sigs))
if new:
    print("NEW DIFFERENCES")
    show(new)
else:
    print("No new differences.")

print(f"\nKnown, intended differences: {len(known)}")
for function, argument, *_ in known:
    print(f"  {function} '{argument}': {KNOWN[(function, argument)]}")

# Known differences that no longer occur can be removed from KNOWN.
stale = sorted(set(KNOWN) - {(d[0], d[1]) for d in differences})
if stale:
    print("\nNo longer differ (remove from KNOWN):")
    for function, argument in stale:
        print(f"  {function} '{argument}'")

print(
    f"\n{len(new)} new and {len(known)} known differences in "
    f"{n_functions} functions. Details: {SIG / 'differences.csv'}"
)

# A failing exit code marks the check as failed in CI.
sys.exit(1 if new else 0)
