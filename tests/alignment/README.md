# Alignment with r-tidyfinance

These scripts check that py-tidyfinance and its R counterpart
[r-tidyfinance](https://github.com/tidy-finance/r-tidyfinance) give the
same results and have the same function signatures.

- **Results:** `run_python.py` simulates a monthly panel with a fixed
  seed, writes it to `inputs/`, and runs portfolio sorts, lagged
  variables, and Fama-MacBeth regressions on it. `run_r.R` runs the
  same cases in R on the same inputs. `compare.py` compares the results
  case by case within a tolerance of 1e-8.
- **Signatures:** `signatures_python.py` and `signatures_r.R` write the
  arguments and defaults of every public function, and
  `compare_signatures.py` reports the differences. Intended
  differences, e.g. Python names that cannot start with a dot, are
  listed in `KNOWN` in `compare_signatures.py`.

`compare.py` and `compare_signatures.py` exit with status 1 if a case is
not aligned or a new signature difference appears.

## In CI

The workflow `.github/workflows/alignment.yml` runs on every pull
request, compares with the latest release of r-tidyfinance through
`run_all.py`, and is informational: it does not block merging.

`run_all.py` writes a short summary to `results/summary.md`. The
workflow shows it at the top of the run page and posts it as a comment
on the pull request, which it updates on every run, so there is one
comment per pull request. Pull requests from forks only get the summary
on the run page, because GitHub does not let their workflows comment.

## Locally

The R scripts load r-tidyfinance from the folder in the environment
variable `R_TIDYFINANCE_PATH`, or by default from a folder
`r-tidyfinance` next to `py-tidyfinance`. They need the R packages
`pkgload` and `nanoparquet` and the dependencies of r-tidyfinance.

From the repository root, run all six steps at once:

```
uv run python tests/alignment/run_all.py
```

`run_all.py` takes Rscript from the environment variable `RSCRIPT`, from
the PATH, or, on Windows, from the newest installation under
`C:\Program Files\R`. It exits with status 1 if the results or the
signatures differ. The six scripts can also be run one by one, in this
order: `run_python.py`, `run_r.R`, `compare.py`, `signatures_python.py`,
`signatures_r.R`, `compare_signatures.py`.

The generated `inputs/`, `results/`, and `signatures/` folders are not
committed.
