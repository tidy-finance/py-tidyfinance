"""Alignment check, step 1: write the shared inputs and the Python results.

Run this first, then run_r.R, then compare.py. Uses the local
py-tidyfinance (not the installed package).
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl

BASE = Path(__file__).resolve().parent
# The repository root, so the local package is imported.
sys.path.insert(0, str(BASE.parents[1]))

from tidyfinance.lagging import add_lagged_columns, join_lagged_values  # noqa: E402
from tidyfinance.portfolios import (  # noqa: E402
    breakpoint_options,
    compute_portfolio_returns,
    filter_options,
    implement_portfolio_sort,
    portfolio_sort_options,
)
from tidyfinance.regression import estimate_fama_macbeth  # noqa: E402

INPUTS = BASE / "inputs"
RESULTS = BASE / "results" / "python"
INPUTS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


# %% Inputs


def month_starts(start_year, n_months):
    return [
        dt.date(start_year + i // 12, i % 12 + 1, 1) for i in range(n_months)
    ]


def make_inputs(seed=2026, n_stocks=200):
    """A monthly panel with entries, exits, exchanges, and missing values,
    plus annual book equity with June, September, and December fiscal
    year-ends."""
    rng = np.random.default_rng(seed)
    dates = month_starts(2000, 120)

    rows = []
    for permno in range(1, n_stocks + 1):
        start = int(rng.integers(0, 40)) if rng.random() < 0.3 else 0
        end = int(rng.integers(80, 120)) if rng.random() < 0.2 else 120
        exchange = rng.choice(["NYSE", "NASDAQ", "AMEX"], p=[0.4, 0.45, 0.15])
        for d in dates[start:end]:
            rows.append((permno, d, str(exchange)))
    panel = pl.DataFrame(
        rows,
        schema={"permno": pl.Int32, "date": pl.Date, "exchange": pl.String},
        orient="row",
    )
    n = panel.height

    def with_nulls(values, share):
        values = values.astype(float)
        values[rng.random(n) < share] = np.nan
        return pl.Series(values).fill_nan(None)

    panel = panel.with_columns(
        mktcap_lag=with_nulls(rng.lognormal(5, 1.5, n), 0.02),
        prc_lag=with_nulls(rng.uniform(0.5, 100, n), 0.01),
        ret_excess=pl.Series(rng.normal(0.01, 0.1, n)),
        size=pl.Series(rng.normal(0, 1, n)),
        bm=with_nulls(rng.lognormal(0, 0.5, n), 0.05),
        mom=with_nulls(rng.normal(0, 0.3, n), 0.03),
    )

    annual_rows = []
    for permno in range(1, n_stocks + 1):
        fye_month = int(rng.choice([6, 9, 12]))
        for year in range(1999, 2010):
            annual_rows.append(
                (
                    permno,
                    dt.date(year, fye_month, 1),
                    float(rng.lognormal(3, 1)),
                )
            )
    annual = pl.DataFrame(
        annual_rows,
        schema={"permno": pl.Int32, "date": pl.Date, "be": pl.Float64},
        orient="row",
    )

    # Monthly panel in which book equity is only filled at fiscal year-ends
    panel_be = panel.select(["permno", "date"]).join(
        annual, on=["permno", "date"], how="left", maintain_order="left"
    )
    return panel, annual, panel_be


panel, annual, panel_be = make_inputs()
panel.write_parquet(INPUTS / "panel.parquet")
annual.write_parquet(INPUTS / "annual.parquet")
panel_be.write_parquet(INPUTS / "panel_be.parquet")


# %% Cases (keep in sync with run_r.R)

bp_nyse_5 = breakpoint_options(n_portfolios=5, breakpoints_exchanges="NYSE")
fm_data = panel.drop_nulls(["ret_excess", "size", "bm"])

cases = {
    "uni_monthly": lambda: compute_portfolio_returns(
        panel,
        "size",
        "univariate",
        breakpoint_options_main=bp_nyse_5,
        quiet=True,
    ),
    "biv_dep_monthly": lambda: compute_portfolio_returns(
        panel,
        ["bm", "size"],
        "bivariate-dependent",
        breakpoint_options_main=breakpoint_options(
            n_portfolios=3,
            breakpoints_exchanges="NYSE",
            breakpoints_min_size_threshold=0.2,
        ),
        breakpoint_options_secondary=breakpoint_options(n_portfolios=2),
        quiet=True,
    ),
    "biv_ind_annual": lambda: compute_portfolio_returns(
        panel,
        ["bm", "size"],
        "bivariate-independent",
        rebalancing_month=7,
        breakpoint_options_main=breakpoint_options(n_portfolios=3),
        breakpoint_options_secondary=breakpoint_options(n_portfolios=2),
        quiet=True,
    ),
    "ips_annual_formation": lambda: implement_portfolio_sort(
        panel,
        "bm",
        "univariate",
        rebalancing_month=7,
        portfolio_sort_options=portfolio_sort_options(
            filter_options=filter_options(
                min_stock_price=5, min_size_quantile=0.2
            ),
            breakpoint_options_main=bp_nyse_5,
        ),
        quiet=True,
    ),
    "ips_annual_every_period": lambda: implement_portfolio_sort(
        panel,
        "bm",
        "univariate",
        rebalancing_month=7,
        portfolio_sort_options=portfolio_sort_options(
            filter_options=filter_options(
                min_stock_price=5,
                min_size_quantile=0.2,
                timing="every_period",
            ),
            breakpoint_options_main=bp_nyse_5,
        ),
        quiet=True,
    ),
    "staggered_momentum": lambda: compute_portfolio_returns(
        panel,
        "mom",
        "univariate",
        holding_period=6,
        skip=1,
        breakpoint_options_main=breakpoint_options(n_portfolios=10),
        quiet=True,
    ),
    "ips_staggered_screens": lambda: implement_portfolio_sort(
        panel,
        ["mom", "size"],
        "bivariate-dependent",
        holding_period=3,
        portfolio_sort_options=portfolio_sort_options(
            filter_options=filter_options(min_stock_price=5),
            breakpoint_options_main=breakpoint_options(n_portfolios=3),
            breakpoint_options_secondary=breakpoint_options(n_portfolios=2),
        ),
        quiet=True,
    ),
    "join_lagged_ff": lambda: join_lagged_values(
        panel.select(["permno", "date"]),
        annual,
        id_keys="permno",
        ff_adjustment=True,
    ),
    "join_lagged_window": lambda: join_lagged_values(
        panel.select(["permno", "date"]),
        annual,
        id_keys="permno",
        min_lag="6mo",
        max_lag="18mo",
    ),
    "add_lagged_window": lambda: add_lagged_columns(
        panel.select(["permno", "date", "size", "bm"]),
        cols=["size", "bm"],
        lag="1mo",
        max_lag="3mo",
        by="permno",
        drop_na=True,
    ),
    "add_lagged_ff": lambda: add_lagged_columns(
        panel_be,
        cols="be",
        by="permno",
        drop_na=True,
        ff_adjustment=True,
    ),
    "fama_macbeth_nw": lambda: estimate_fama_macbeth(
        fm_data, "ret_excess ~ size + bm"
    ),
    "fama_macbeth_iid": lambda: estimate_fama_macbeth(
        fm_data, "ret_excess ~ size + bm", vcov="iid"
    ),
}

for name, run in cases.items():
    try:
        result = run()
        result.write_parquet(RESULTS / f"{name}.parquet")
        print(f"{name}: {result.height} rows")
    except Exception as e:  # report and continue with the other cases
        print(f"{name}: FAILED ({type(e).__name__}: {e})")
