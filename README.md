# tidyfinance

![PyPI](https://img.shields.io/pypi/v/tidyfinance?label=pypi%20package)
![PyPI Downloads](https://img.shields.io/pypi/dm/tidyfinance)
[![python-package.yml](https://github.com/tidy-finance/py-tidyfinance/actions/workflows/python-package.yml/badge.svg)](https://github.com/tidy-finance/py-tidyfinance/actions/workflows/python-package.yml)
<!-- [![codecov.yml](https://codecov.io/gh/tidy-finance/py-tidyfinance/graph/badge.svg)](https://app.codecov.io/gh/tidy-finance/py-tidyfinance) -->
[![License:
MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Helper functions for empirical research in financial economics, addressing a variety of topics covered in [Scheuch, Voigt, Weiss, and Frey (2024)](https://doi.org/10.1201/9781032684307). The package is designed to provide shortcuts for issues extensively discussed in the book, facilitating easier application of its concepts. For more information and resources related to the book, visit [tidy-finance.org](https://www.tidy-finance.org).

Researchers who want to reproduce or modify a published factor usually rebuild its construction from scratch, and small differences in breakpoints, sample filters, weights, or the timing of accounting data change the results. `tidyfinance` turns each step of factor construction, from downloading and cleaning raw data to portfolio sorts and Fama-MacBeth regressions, into a function, and each construction choice into an argument with a conventional default. It serves researchers, PhD students, and instructors who work in Python. Its interface and results match the R package [tidyfinance](https://github.com/tidy-finance/r-tidyfinance).

**Documentation:** [python.tidy-finance.org](https://python.tidy-finance.org) (function reference with examples).

## Installation

You can install the release version from [PyPI](https://pypi.org/project/tidyfinance/):

```
pip install tidyfinance
```

You can install the development version from GitHub:

```
pip install "git+https://github.com/tidy-finance/py-tidyfinance"
```

## Usage

Import the package:

```python
import tidyfinance as tf
```

## Example: Build a Factor Without WRDS Access

The example below builds the asset growth factor of Cooper, Gulen, and Schill (2008) from raw CRSP and Compustat panels. With `"Pseudo Data"`, it runs without a WRDS subscription on simulated panels that have the WRDS column layout (the values are random and not suitable for inference). Replace `"Pseudo Data"` with `"WRDS"` to run it on the real data.

```python
import polars as pl
import tidyfinance as tf

crsp = tf.download_data(
    "Pseudo Data",
    "crsp_monthly",
    start_date="1972-01-01",
    end_date="2024-12-31",
    add_ccm_links=True,
)
compustat = tf.download_data(
    "Pseudo Data",
    "compustat_annual",
    start_date="1972-01-01",
    end_date="2024-12-31",
).select("gvkey", "date", "at")

# Asset growth: the change in total assets over the previous fiscal year
signal = (
    tf.add_lagged_columns(compustat, cols="at", lag="1y", by="gvkey")
    .with_columns(asset_growth=pl.col("at") / pl.col("at_lag") - 1)
    .filter(pl.col("asset_growth").is_finite())
    .select("gvkey", "date", "asset_growth")
)

# Fama-French timing: fiscal-year data from July of the following year
sorting_data = tf.join_lagged_values(
    crsp, signal, id_keys="gvkey", ff_adjustment=True
)

# Quintiles with NYSE breakpoints, rebalanced every July
options = tf.portfolio_sort_options(
    breakpoint_options_main=tf.breakpoint_options(
        n_portfolios=5, breakpoints_exchanges="NYSE"
    )
)
portfolios = tf.implement_portfolio_sort(
    sorting_data,
    sorting_variables="asset_growth",
    sorting_method="univariate",
    rebalancing_month=7,
    portfolio_sort_options=options,
)

# Low minus high asset growth
factor = tf.compute_long_short_returns(portfolios, direction="bottom_minus_top")
```

`factor` holds the value-weighted, equal-weighted, and capped value-weighted long-short returns for each month.

## Choosing a Data Frame Backend

The package is implemented in [polars](https://pola.rs/), and since
version 0.9.0 the public `tidyfinance` API returns polars data frames by
default, as used throughout the book. If you prefer
[pandas](https://pandas.pydata.org/), switch the global backend with
`set_backend()`. The pandas backend needs the optional `pandas` extra:

```
pip install "tidyfinance[pandas]"
```

```python
import tidyfinance as tf

tf.set_backend("pandas")

# Returns a pandas DataFrame
data = tf.download_data(
    domain="Fama-French",
    dataset="Fama/French 3 Factors",
    start_date="2000-01-01",
    end_date="2020-12-31",
)

# Subsequent calls also return pandas
tf.estimate_model(data, "mkt_excess ~ smb + hml")
tf.set_backend("polars")  # back to the default
```

The setting applies to the whole public API, so any data-bearing function honors it. Pandas data frames are also accepted as input regardless of the active backend (they are converted to polars internally), so results from one call can be fed straight into the next. Under the default `polars` backend there is no conversion overhead at all, since polars is the native representation. You can check the current setting with `tf.get_backend()`.

> **Note:** Before version 0.9.0, the default backend was `pandas`. If your code expects pandas data frames, call `tf.set_backend("pandas")` once after importing the package.

## Data providers

Use `tf.list_supported_datasets()` for the current dataset names. The
catalogue below counts entries, including variants such as different
frequencies. The five simulated datasets are available without credentials.

| Domain | Entries | What you can download | Subscription required |
| --- | ---: | --- | --- |
| `Fama-French` | 297 | Factors, portfolio returns and breakpoints | No |
| `WRDS` | 7 | CRSP, Compustat, links, FISD and TRACE | Yes, for the relevant databases |
| `Global Q` | 6 | q-factor returns at multiple frequencies | No |
| `Tidy Finance` | 6 | Factor library, risk-free rates and intraday S&P 500 data | No |
| `FRED` | 3 | Economic series, FRED-MD and FRED-QD | No |
| `Goyal-Welch` | 3 | Equity premium predictors | No |
| `Economic Policy Uncertainty` | 2 | Policy uncertainty indexes | No |
| `Open Source Asset Pricing` | 1 | Long-short returns and firm-level signals | No |
| `Global Factor Data` | 1 | Factors, portfolios and industry returns by region | No, for non-commercial use |
| `Pastor-Stambaugh` | 1 | Liquidity factors | No |
| `Stambaugh-Yuan` | 1 | Mispricing factors | No |
| `Baker-Wurgler` | 1 | Investor sentiment | No |
| `Ludvigson` | 1 | Macro, financial and real uncertainty | No |
| `Damodaran` | 1 | Industry cost of capital | No |
| `Stock Prices` | 1 | Yahoo Finance prices | No |
| `Index Constituents` | 1 | Stock index membership | No |
| `Pseudo Data` | 5 | Simulated CRSP and Compustat panels and links | No |

## Download Open Source Data

The main functionality of the `tidyfinance` package centers around data download. You can download most of the data that we used in [Tidy Finance with Python](https://www.tidy-finance.org/index.html) using the `download_data()` function or its children.

The function always requires a `domain` argument and depending on the domain typically also a `dataset`. For instance, to download monthly Fama-French factors, you have to provide the dataset name according to [Ken French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

```python
tf.download_data(
    domain="Fama-French",
    dataset="Fama/French 5 Factors (2x3) [Daily]",
    start_date="2000-01-01",
    end_date="2020-12-31",
)
```

For [q factors](https://global-q.org/index.html), you provide the relevant file name:

```python
tf.download_data(
    domain="Global Q",
    dataset="q5_factors_monthly_2024",
    start_date="2000-01-01",
    end_date="2020-12-31",
)
```

To download the Welch and Goyal (2008) macroeconomic predictors for monthly, quarterly, or annual frequency:

```python
tf.download_data(
    domain="Goyal-Welch",
    dataset="monthly",
    start_date="2000-01-01",
    end_date="2020-12-31",
)
```

To download data from [Open Source Asset Pricing](https://www.openassetpricing.com/) (OSAP), which comes from the [OSAP dataset on Hugging Face](https://huggingface.co/datasets/OpenSourceAP/CrossSection):

```python
tf.download_data(
    domain="Open Source Asset Pricing",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

`dataset` selects the long-short returns (the default), the signal documentation (`"signal_doc"`), or the firm-level predictors (`"predictors"` or `"signed_predictors"`, about 2 GB each). `signals` selects predictors by their OSAP names, and `release` selects an earlier data release:

```python
tf.download_data(
    domain="Open Source Asset Pricing",
    dataset="signed_predictors",
    start_date="2020-01-01",
    end_date="2020-12-31",
    signals=["BM", "Mom12m"],
)
```

To download characteristic-managed portfolio (factor) returns from [Global Factor Data](https://jkpfactors.com/data), select a region, the factor content (a single factor, a theme, `"all_themes"`, or `"all_factors"`), a frequency, and a weighting scheme:

```python
tf.download_data(
    domain="Global Factor Data",
    region="usa",
    factors="all_factors",
    frequency="monthly",
    weighting="vw_cap",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

The `dataset` argument also gives access to the underlying long-short portfolios (`"portfolios"`), industry returns (`"industry"`), and the reference files `"nyse_cutoffs"` and `"return_cutoffs"`:

```python
tf.download_data(
    domain="Global Factor Data",
    dataset="industry",
    region="usa",
    classification="gics",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

Use `tf.list_supported_jkp_factors()` to see the available regions, or `tf.list_supported_jkp_factors("usa")` to see the factors available for a region.

To download the liquidity factors of Pastor and Stambaugh (2003) from [Robert Stambaugh's data library](https://fnce.wharton.upenn.edu/profile/stambaug/#misc):

```python
tf.download_data(
    domain="Pastor-Stambaugh",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download the mispricing factors of Stambaugh and Yuan (2017) from [Robert Stambaugh's data library](https://fnce.wharton.upenn.edu/profile/stambaug/#misc), optionally selecting `"monthly"` (the default) or `"daily"` data. Note that the source files currently end in December 2016:

```python
tf.download_data(
    domain="Stambaugh-Yuan",
    dataset="monthly",
    start_date="2015-01-01",
    end_date="2016-12-31",
)
```

To download the monthly investor sentiment index of Baker and Wurgler (2006, 2007) from [Jeffrey Wurgler's website](https://pages.stern.nyu.edu/~jwurgler/). Reading the Excel file requires the optional `excel` extra (`pip install "tidyfinance[excel]"`):

```python
tf.download_data(
    domain="Baker-Wurgler",
    dataset="sentiment_monthly",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download the monthly Economic Policy Uncertainty index of Baker, Bloom, and Davis (2016) from [policyuncertainty.com](https://www.policyuncertainty.com/us_monthly.html), optionally selecting `"epu_monthly"` (the default, the news-based index from 1900) or `"epu_three_component_monthly"` (the legacy three-component index from 1985). Reading the Excel file requires the optional `excel` extra (`pip install "tidyfinance[excel]"`):

```python
tf.download_data(
    domain="Economic Policy Uncertainty",
    dataset="epu_monthly",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download the monthly macro, financial, and real uncertainty indexes of Jurado, Ludvigson, and Ng (2015) and Ludvigson, Ma, and Ng (2021) from [Sydney Ludvigson's website](https://www.sydneyludvigson.com/macro-and-financial-uncertainty-indexes), optionally selecting the forecast `horizon` in months (`1`, the default, `3`, or `12`). The function finds the current file on the website, whose name changes with each update. Reading the Excel files requires the optional `excel` extra (`pip install "tidyfinance[excel]"`):

```python
tf.download_data(
    domain="Ludvigson",
    dataset="uncertainty_monthly",
    start_date="2020-01-01",
    end_date="2020-12-31",
    horizon=1,
)
```

To download the cost of capital (WACC) by industry from [Aswath Damodaran's data library](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/data.html), optionally selecting a `region` (e.g., `"us"`, the default, or `"europe"`) and archived years via `year`. Reading the Excel files requires the optional `excel` extra (`pip install "tidyfinance[excel]"`):

```python
tf.download_data(
    domain="Damodaran",
    dataset="wacc",
    region="us",
    year=[2023, 2024],
)
```

To download multiple series from the Federal Reserve Economic Data (FRED):

```python
tf.download_data(
    domain="FRED",
    series=["GDP", "CPIAUCNS"],
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download the FRED-MD / FRED-QD (McCracken-Ng) macroeconomic databases, a curated, balanced panel of monthly or quarterly macro series with McCracken-Ng stationarity transform codes. Set `transform=True` to apply the transforms, and `vintage` to a `"YYYY-MM"` label or `"all"` to access historical (real-time) releases:

```python
tf.download_data(domain="FRED", dataset="FRED-MD", transform=True)

tf.download_data(domain="FRED", dataset="FRED-QD", vintage="2020-03")
```

To download stock prices from Yahoo Finance:

```python
tf.download_data(
    domain="Stock Prices",
    symbols=["AAPL", "MSFT"],
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download index constituents from selected ETF holdings:

```python
tf.download_data(domain="Index Constituents", index="S&P 500")
```

If the download fails, save the holdings CSV from the ETF's web page and read it from disk instead:

```python
tf.download_data(domain="Index Constituents", path="holdings.csv")
```

You can also download high-frequency data for the S&P 500 that we host on Hugging Face:

```python
tf.download_data(
    domain="Tidy Finance",
    dataset="high_frequency_sp500",
    start_date="2007-07-26",
    end_date="2007-07-27",
)
```

## Download WRDS Data

You can also download data directly from [Wharton Research Data Services (WRDS)](https://wrds-www.wharton.upenn.edu/) if you have access to the underlying data and set your credentials via the environment variables `WRDS_USER` and `WRDS_PASSWORD` (e.g., in a `.env` file) or the `set_wrds_credentials()` helper function:

```python
tf.set_wrds_credentials()
```

A WRDS account alone is not enough to connect: you also need to enroll in two-factor authentication (Duo) and accept the WRDS terms of use on the WRDS website. When you connect, approve the Duo push notification on your device. See `help(tf.get_wrds_connection)` for the full setup checklist.

The WRDS downloads tell you when they connect and how long the download took. Pass `quiet=True` to suppress these messages.

To download monthly CRSP data:

```python
tf.download_data(
    domain="WRDS",
    dataset="crsp_monthly",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download annual (or quarterly) Compustat data:

```python
tf.download_data(
    domain="WRDS",
    dataset="compustat_annual",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

To download the CRSP-Compustat linking table:

```python
tf.download_data(domain="WRDS", dataset="ccm_links")
```

To download bond characteristics from Mergent FISD:

```python
tf.download_data(domain="WRDS", dataset="fisd")
```

To download Enhanced TRACE data for selected bonds:

```python
tf.download_data(
    domain="WRDS",
    dataset="trace_enhanced",
    cusips=["00101JAH9"],
    start_date="2019-01-01",
    end_date="2021-12-31",
)
```

## Factor Library Tools

You can download pre-computed portfolio returns from the [Tidy Finance Factor Library](https://factors.tidy-finance.org) hosted on Hugging Face:

```python
tf.download_data(
    domain="Tidy Finance",
    dataset="factor_library",
    sorting_variable="assetgrowth",
)
```

The package also provides functions to construct your own factor portfolios:

```python
# Portfolio sorts and long-short returns
tf.compute_portfolio_returns()
tf.compute_long_short_returns()

# Configuration helpers
tf.breakpoint_options()
tf.data_options()

# Rolling and lagging
tf.add_lagged_columns()
tf.join_lagged_values()
tf.compute_rolling_value()

# Regression estimation
tf.estimate_model()
tf.estimate_betas()
tf.estimate_fama_macbeth()
```

## Other Helpers

We include functions to check out content from [tidy-finance.org](https://www.tidy-finance.org/index.html):

```python
tf.list_tidy_finance_chapters()
tf.open_tidy_finance_website()
```

There are also some simple helpers for regression analyses:

```python
tf.winsorize()
tf.trim()
tf.create_summary_statistics()
```

## Getting Help and Contributing

- **Questions and support:** open an [issue](https://github.com/tidy-finance/py-tidyfinance/issues/new/choose) with the "Question" template.
- **Bug reports:** open an [issue](https://github.com/tidy-finance/py-tidyfinance/issues/new/choose) with the "Bug report" template and a minimal example, ideally with `domain="Pseudo Data"`.
- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, tests, and conventions.

Please note that this project follows a [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you agree to abide by its terms.

## Citation

If you use `tidyfinance` in your research, please cite the package and the book (see [CITATION.cff](CITATION.cff)):

> Scheuch, C., Voigt, S., Weiss, P., and Frey, C. (2024). *Tidy Finance with Python*. Chapman and Hall/CRC. https://doi.org/10.1201/9781032684307
