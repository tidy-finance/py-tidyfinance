---
title: "tidyfinance: Transparent factor construction for empirical asset pricing in Python"
tags:
  - Python
  - finance
  - asset pricing
  - portfolio sorts
  - CRSP
  - Compustat
  - reproducible research
authors:
  - name: Christoph Frey
    orcid: 0000-0002-9937-0903
    corresponding: true
    affiliation: 1
  - name: Christoph Scheuch
    orcid: 0009-0004-0423-6819
    affiliation: 2
  - name: Stefan Voigt
    orcid: 0000-0001-5619-3161
    affiliation: "3, 4"
  - name: Patrick Weiss
    orcid: 0000-0002-9282-5872
    affiliation: 5
affiliations:
  - name: Lancaster University Management School, United Kingdom
    index: 1
  - name: School of Business and Economics, Humboldt University of Berlin, Germany
    index: 2
  - name: Department of Economics, University of Copenhagen, Denmark
    index: 3
  - name: Danish Finance Institute, Denmark
    index: 4
  - name: Department of Business and Economics, Reykjavík University, Iceland
    index: 5
date: 27 October 2026
bibliography: paper.bib
---

# Summary

Researchers in finance study why some stocks earn higher returns than others. To do so, they sort stocks into portfolios by a *characteristic*, such as firm size or how fast a firm's assets grow. They then buy stocks at one end of the sort (go long) and sell borrowed stocks at the other end (go short), profiting when the former outperform the latter. The return on this strategy is called a *factor*. Factors are key ingredients for explaining asset prices, implementing investment strategies, and evaluating risk models.

Building a factor takes three steps: collecting and cleaning stock returns and company accounting data, measuring each firm's characteristic using only information that was public at the time, and forming the portfolios. Each step involves multiple decisions, such as which stocks to include, how long to wait until accounting data are public, and how to weight stocks within a portfolio. These decisions change the results, yet published factors rarely come with the code that made them.

`tidyfinance` is a Python package that implements the three steps as functions. It downloads and cleans data from the main sources of academic research in finance, prepares characteristics with explicit timing, forms portfolios, and estimates the return premium of a characteristic. Decisions are explicit, documented arguments, so any change is visible in the code. A companion R package of the same name shares the interface [@tidyfinance.r; @frey.2026].

# Statement of need

Researchers who want to reproduce or modify a published factor usually rebuild its construction from scratch. Ken French's Data Library, the most widely used factor source, publishes returns without the code that produced them [@fama.2023], and most projects that do publish code release fixed scripts [@chen.2022; @jensen.2023]. Yet construction choices change results. @hou.2020. @soebhag.2024, and @scheuch.2026 show that reasonable changes to breakpoints, filters, and weights change portfolio-sort results materially, and @akey.2026 show that the returns in Ken French's library change when its method changes.

`tidyfinance` is for researchers, PhD students, and instructors who want to build factors in Python in a transparent way. This work starts with raw data, usually stock returns from the Center for Research in Security Prices (CRSP) and accounting data from Compustat, both accessed through Wharton Research Data Services (WRDS). The package downloads and cleans these data, so users do not have to write their own SQL and cleaning code. Users then build the factor by setting arguments, and to test a different choice they change one argument instead of rewriting a script. Beyond CRSP and Compustat, the package also standardizes access to corporate bond data (TRACE, FISD), FRED, and other providers.

# State of the field

General-purpose Python packages cover data access or estimation, but not the portfolio construction in between. The `wrds` package [@wrds.python] opens a connection to WRDS and leaves universe filters, delisting adjustments, and the CRSP-Compustat link to the user. `pandas-datareader` [@pandas.datareader] and `yfinance` [@yfinance] retrieve FRED series, French library files, and market prices, without the cleaning conventions of asset pricing studies. `linearmodels` [@linearmodels] estimates Fama-MacBeth regressions and linear factor models, but users have to prepare the returns and characteristics themselves.

Other projects start from the opposite end and supply finished factor returns, sometimes with the scripts that produced them, fixed at a release date. For example, Open Asset Pricing [@chen.2022; @chen.2025] publishes the construction code for 212 cross-sectional signals, written in Python since version 2.0, and the `openassetpricing` package [@li.2024] downloads the resulting signals and portfolio returns. The Global Factor Data project also publishes its construction code in Python [@jensen.2023]. However, to change a construction choice, such as the month in which the portfolios are formed, users have to modify the original code.

A few Python packages come closer to `tidyfinance`. PyBondLab [@rossetti.2026] implements portfolio sorts for corporate bonds, but leaves data download and cleaning to the user. Three packages go from raw WRDS data to portfolio returns for stocks, each for a specific purpose: `famafrench` [@jauregui.2020] replicates Ken French's library, PyAnomaly [@han.2024] generates more than 200 published firm characteristics, and AssayingAnomalies [@novymarx.2026] tests whether a new return predictor adds to the known ones. None of them focuses on the construction itself. `tidyfinance` does: users bring any characteristic, and each choice between the raw data and the factor return is an argument they can see, report, and change. 

# Software design

The package is built around the three steps of constructing a factor. Each step has its own functions, so users can run the full workflow or use single steps in their own code, and every choice they make along the way is a documented argument. This design follows the open-source textbooks *Tidy Finance with R* and *Tidy Finance with Python* [@scheuch.2023; @scheuch.2024].

**Step 1: Collecting and cleaning data.** A factor combines data from several sources, and each source comes with its own format and errors. `download_data()` therefore gives access to 333 datasets from 16 providers through one function and applies the cleaning rules that are standard in the literature. For example, it includes the final return of a stock that leaves the exchange [@bali.2016], and it removes erroneous bond trades [@dicknielsen.2009]. All monthly data are dated to the first of the month, so different sources can be combined easily. Because CRSP and Compustat require a subscription, the package can also simulate both, so that students and reviewers can run the full workflow without access.

**Step 2: Measuring the characteristic.** With clean data, users compute the characteristic by which they want to sort stocks, such as the growth of a firm's assets. Here, timing matters. Firms publish their annual accounts months after the fiscal year ends, so using the numbers too early would give the portfolio information that no investor had at the time. The package therefore makes the time lag an explicit choice: users set it themselves or apply the rule of @fama.1993, which uses the accounts of a fiscal year from July of the following year.

**Step 3: Forming portfolios.** Once each stock has a characteristic, `implement_portfolio_sort()` sorts the stocks into portfolios and computes the portfolio returns. Its arguments cover how many portfolios to form, which stocks to include, how to weight them, and how often to update the portfolios. We accept a long list of arguments because hidden choices make published factors hard to reproduce. The choice of stocks needs special care: removing a stock because its price drops later would bring future information into the portfolio, so by default such filters apply only when the portfolios are formed. In addition to portfolio sorts, `estimate_fama_macbeth()` runs the regressions of @fama.1973 with standard errors that account for autocorrelation [@newey.1987].

The code below puts the three steps together and builds an asset growth factor after @cooper.2008. It runs on simulated data. Setting `domain` to `"WRDS"` switches to the original data.

```python
import polars as pl
import tidyfinance as tf

domain = "Pseudo Data"  # or "WRDS" with a subscription
start_date = "1972-01-01"
end_date = "2025-12-31"

# Step 1: Collect and clean the data
crsp = tf.download_data(
    domain,
    "crsp_monthly",
    start_date=start_date,
    end_date=end_date,
    add_ccm_links=True,
)
compustat = tf.download_data(
    domain,
    "compustat_annual",
    start_date=start_date,
    end_date=end_date,
    additional_columns=["at"],
).select("gvkey", "date", "at")

# Step 2: Measure the characteristic
signal = (
    tf.add_lagged_columns(compustat, cols="at", lag="1y", by="gvkey")
    .with_columns(asset_growth=pl.col("at") / pl.col("at_lag") - 1)
    .filter(pl.col("asset_growth").is_finite())
    .select("gvkey", "date", "asset_growth")
)
sorting_data = tf.join_lagged_values(
    crsp, signal, id_keys="gvkey", ff_adjustment=True
)

# Step 3: Form portfolios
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
factor = tf.compute_long_short_returns(portfolios, direction="bottom_minus_top")
```

`factor` contains the monthly return difference between firms with low and high asset growth, with stocks weighted equally, by market value, or by capped market value.

The package processes data in polars [@polars], because building factors means joining and grouping tables with millions of rows, which polars does in parallel. For users who work in pandas [@mckinney.2010], `set_backend("pandas")` accepts and returns pandas data frames, while the code underneath stays the same.

The Python and R packages follow the same specification, and automated tests check that they stay aligned. Co-authors can therefore work in different languages and still get the same portfolio returns. Whenever the Python code changes, these alignment tests run both packages on the same simulated data, and the results, for example portfolio returns, lagged variables, and Fama-MacBeth estimates, must agree to eight decimal places. Because even tiny numerical differences can move a stock into another portfolio, both packages compute the portfolio cutoffs with the same arithmetic. The tests also compare the names, arguments, and defaults of all functions. In addition, more than 1,000 unit tests run on Windows, macOS, and Linux.

# Research impact statement

`tidyfinance` has been on PyPI since March 2025 and has been downloaded more than 22,000 times ([pepy.tech](https://pepy.tech/projects/tidyfinance), including automated installations). Its R counterpart [@tidyfinance.r], which shares the specification, has been downloaded more than 25,000 times from CRAN since March 2024 ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/2024-01-01:2026-12-21/tidyfinance)). Courses at at least ten universities teach using Tidy Finance (Copenhagen, LUISS, Aalborg, Buffalo, Freiburg, TU Chemnitz, Copenhagen Business School, HU Berlin, WU Vienna, and Cambridge), as do the [Barcelona School of Economics summer school](https://web.archive.org/web/20260520040909/https://bse.eu/summer-school/data-science-finance/tidy-finance-reproducible-research-in-data-science) and a [PhD workshop](https://www.vgsf.ac.at/reproducible-research-workflows-workshop/) at the Vienna Graduate School of Finance (2024, 2025, and 2026). In addition, 30 to 45 master's theses at the University of Copenhagen have used it. It was also presented at [PyCon DE & PyData 2026](https://2026.pycon.de/talks/XGL37G/).

Tidy Finance is cited in published research by others, including articles in the *Journal of Econometrics* [@luger.2025], the *Journal of Futures Markets* [@byun.2025], and *Finance Research Open* [@fan.2026]. We also draw on it in our own research, with articles in the *Journal of Financial and Quantitative Analysis* [@schwarz.2026] and *The Review of Asset Pricing Studies* [@handler.2026], and with working papers on the return premium of construction choices [@scheuch.2026], their role in asset pricing models [@gruber.2026], and the estimation of covariance matrices [@happersberger.2026].

[tidy-finance.org](https://www.tidy-finance.org), the companion website of the books [@scheuch.2023; @scheuch.2024], documents the packages and uses them in its chapters. It has about 69,000 unique visitors per month (including automated traffic), and external authors contribute to its [blog](https://blog.tidy-finance.org). Through `download_data("Tidy Finance", "factor_library")`, both packages give access to the [Tidy Finance factor library](https://huggingface.co/datasets/tidy-finance/factor-library) on Hugging Face, downloaded more than 22,000 times since March 2026. Users outside the author team have reported issues and contributed several pull requests to both the Python and the R package.

# AI usage disclosure

We used generative AI while developing the package and writing its documentation and this paper. The tools were Claude (Opus 4.8 to 5.6, Sonnet 5, and Fable 5) and GitHub Copilot. For the code, they helped with drafting, refactoring, writing tests, and code review. For the documentation and this paper, they helped with drafting and editing. We made all design decisions and reviewed, edited, and validated all AI-assisted code and text. We checked the correctness of the code with the unit tests and the comparison with the R package.

# Acknowledgements

Stefan Voigt thanks the Danish Finance Institute for financial support. This work was supported by the Independent Research Fund Denmark (Danmarks Frie Forskningsfond, DFF), grant ID 10.46540/6243-00017B. The Tidy Finance factor library was supported by a 2024 Digital Infrastructure Research Grant from the SAMF Data Lab at the University of Copenhagen. The funders had no role in the design of the software or in this paper.

# References
