"""Utility functions module for tidyfinance."""

import warnings
import webbrowser

import numpy as np
import polars as pl

from ._internal import _quantile

_SUMMARY_QUANTILES_BASIC = (0.50,)
_SUMMARY_QUANTILES_DETAIL = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)


def _quantile_label(p: float) -> str:
    """Return the quantile column label, e.g. 0.05 -> 'q05'."""
    return f"q{round(p * 100):02d}"


def create_summary_statistics(
    data: pl.DataFrame,
    *variables: str,
    by: str = None,
    detail: bool = False,
    drop_na: bool = False,
) -> pl.DataFrame:
    """Create summary statistics for specified variables.

    Computes a set of summary statistics for numeric and boolean
    variables in a data frame. It allows users to select specific
    variables for summarization and can calculate statistics for the
    whole dataset or within groups specified by the 'by' argument.
    Additional detail levels for quantiles can be included.

    The function first checks that all specified variables are of a
    numeric dtype (int, float, or bool). If any variables fail this
    check, a 'ValueError' is raised listing the offending columns.
    Boolean columns are summarized as their numeric equivalent — for
    example, the 'mean' of a boolean column is the proportion of True.

    The basic set of summary statistics includes the count of non-null
    values ('n'), 'mean', standard deviation ('sd'), minimum ('min'),
    median ('q50'), and maximum ('max'). If 'detail' is True, the
    function also computes the 1st, 5th, 10th, 25th, 75th, 90th, 95th,
    and 99th percentiles ('q01' through 'q99'). Statistics are computed
    for the whole dataset, or separately for each group when 'by' is
    supplied.

    Missing values (null or NaN) propagate: unless 'drop_na' is True, a
    variable with missing values gets missing statistics, while 'n'
    still counts its non-missing values. With 'drop_na=True', missing
    values are dropped separately for each variable, together with
    observations whose 'by' group is missing.

    Parameters
    ----------
    data : pl.DataFrame
        Data frame containing the variables to be summarized.
    *variables : str
        Names of the columns in the data frame to summarize, e.g.
        'create_summary_statistics(data, "ret", "size")'. A single list
        of names is accepted as well. These variables must be of a
        numeric dtype (int, float, or bool).
    by : str, optional
        Column name to group the data before summarizing. If None (the
        default), summary statistics are computed across all
        observations.
    detail : bool, default False
        Whether to compute detailed summary statistics, including
        additional quantiles. When False, computes basic statistics
        (n, mean, sd, min, q50, max). When True, additional quantiles
        (q01, q05, q10, q25, q75, q90, q95, q99) are computed.
    drop_na : bool, default False
        Whether to drop missing values for each variable before
        summarizing. If False, statistics of a variable with missing
        values are missing.

    Returns
    -------
    pl.DataFrame
        Data frame with summary statistics for each selected variable,
        sorted by 'variable'. If 'by' is specified, the grouping column
        follows 'variable' and the rows are sorted by both. Each row
        represents a variable (and a group if 'by' is used), and each
        column contains the computed statistics.

    Examples
    --------
    ```python
    import polars as pl
    from tidyfinance import create_summary_statistics
    data = pl.DataFrame({
        'ret': [0.01, -0.02, 0.03, None, 0.005],
        'size': [100, 200, 150, 300, 250],
        'group': ['A', 'A', 'B', 'B', 'A'],
    })
    # Basic summary across all observations
    create_summary_statistics(data, 'ret', 'size')
    # Grouped summary
    create_summary_statistics(data, 'ret', 'size', by='group')
    # Detailed quantiles
    create_summary_statistics(data, 'ret', detail=True)
    ```
    """
    if len(variables) == 1 and isinstance(variables[0], (list, tuple)):
        variables = variables[0]
    variables = list(variables)
    if not variables:
        raise ValueError("Pass at least one variable to summarize.")

    non_numeric_vars = [
        var
        for var in variables
        if not (data.schema[var].is_numeric() or data.schema[var] == pl.Boolean)
    ]
    if non_numeric_vars:
        raise ValueError(
            "The following columns are not numeric or boolean: "
            f"{', '.join(non_numeric_vars)}"
        )

    # Cast boolean columns to float so their mean equals the proportion
    # of True in the original.
    bool_cols = [v for v in variables if data.schema[v] == pl.Boolean]
    if bool_cols:
        data = data.with_columns(
            [pl.col(c).cast(pl.Float64) for c in bool_cols]
        )

    quantiles = (
        _SUMMARY_QUANTILES_DETAIL if detail else _SUMMARY_QUANTILES_BASIC
    )

    id_cols = [by] if by else []
    long = data.select(id_cols + list(variables)).unpivot(
        index=id_cols, variable_name="variable", value_name="_value"
    )
    long = long.with_columns(pl.col("_value").cast(pl.Float64).fill_nan(None))

    if drop_na:
        # Drop missing values per variable (and missing groups), so one
        # variable's gaps do not remove observations of another.
        long = long.drop_nulls()

    group_cols = ["variable"] + id_cols
    labels = [_quantile_label(p) for p in quantiles]
    any_null = pl.col("_value").null_count() > 0

    def _na_if_missing(expr: pl.Expr) -> pl.Expr:
        # A variable with missing values gets missing statistics unless
        # 'drop_na' is True; only 'n' counts the non-missing values.
        return pl.when(any_null).then(None).otherwise(expr)

    result = long.group_by(group_cols).agg(
        pl.col("_value").count().cast(pl.Int32).alias("n"),
        _na_if_missing(pl.col("_value").mean()).alias("mean"),
        _na_if_missing(pl.col("_value").std()).alias("sd"),
        _na_if_missing(pl.col("_value").min()).alias("min"),
        pl.col("_value").alias("_values"),
        any_null.alias("_any_null"),
        _na_if_missing(pl.col("_value").max()).alias("max"),
    )

    quantile_values = [
        [None] * len(quantiles)
        if any_null or not values.len()
        else _quantile(values.to_numpy(), quantiles).tolist()
        for values, any_null in zip(result["_values"], result["_any_null"])
    ]
    result = result.with_columns(
        [
            pl.Series(label, [q[i] for q in quantile_values], pl.Float64)
            for i, label in enumerate(labels)
        ]
    )

    ordered_stats = ["n", "mean", "sd", "min"] + labels + ["max"]
    return result.select(group_cols + ordered_stats).sort(
        group_cols, nulls_last=True
    )


def list_supported_indexes() -> pl.DataFrame:
    """Return a DataFrame of supported financial indexes.

    Each row corresponds to one index and pairs the index name with the
    URL of an iShares holdings file, a CSV file for the US funds and a
    fund document (an Excel 2003 XML workbook) for the European funds,
    plus the number of header rows to skip when parsing it. This table
    powers 'download_data_constituents'.

    Returns
    -------
    polars.DataFrame
        A DataFrame with three columns:

        - 'index': name of the financial index (e.g. 'DAX', 'S&P 500').
        - 'url': URL of the file with constituent holdings.
        - 'skip': number of preamble rows in the provider file. Kept for
          compatibility; the header row is now detected automatically.

    Examples
    --------
    ```python
    from tidyfinance import list_supported_indexes
    supported_indexes = list_supported_indexes()
    print(supported_indexes)
    ```
    """
    data = [
        (
            "DAX",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251464&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "EURO STOXX 50",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251783&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "Dow Jones Industrial Average",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251770&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "Russell 1000",
            "https://www.ishares.com/us/products/239707/ishares-russell-1000-etf/latest-holdings.csv",
            9,
        ),
        (
            "Russell 2000",
            "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/latest-holdings.csv",
            9,
        ),
        (
            "Russell 3000",
            "https://www.ishares.com/us/products/239714/ishares-russell-3000-etf/latest-holdings.csv",
            9,
        ),
        (
            "S&P 100",
            "https://www.ishares.com/us/products/239723/ishares-sp-100-etf/latest-holdings.csv",
            9,
        ),
        (
            "S&P 500",
            "https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf/latest-holdings.csv",
            9,
        ),
        (
            "Nasdaq 100",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251896&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "FTSE 100",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251795&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "MSCI World",
            "https://www.ishares.com/us/products/239696/ishares-msci-world-etf/latest-holdings.csv",
            9,
        ),
        (
            "Nikkei 225",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=253742&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "TOPIX",
            "https://www.blackrock.com/jp/individual-en/en/products/279438/fund/1480664184455.ajax?fileType=csv&fileName=1475_holdings&dataType=fund",
            2,
        ),
        (
            "STOXX Europe 600",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251931&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "MDAX",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251845&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "TecDAX",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251975&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "MSCI Emerging Markets",
            "https://www.ishares.com/us/products/239637/ishares-msci-emerging-markets-etf/latest-holdings.csv",
            9,
        ),
        (
            "MSCI Europe",
            "https://www.blackrock.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=de-ishares-v2&locale=de_DE&portfolioId=251860&component=fundDownloadV2&userType=individual",
            2,
        ),
        (
            "MSCI ACWI",
            "https://www.ishares.com/us/products/239600/ishares-msci-acwi-etf/latest-holdings.csv",
            9,
        ),
        (
            "S&P SmallCap 600",
            "https://www.ishares.com/us/products/239774/ishares-core-sp-smallcap-etf/latest-holdings.csv",
            9,
        ),
    ]
    return pl.DataFrame(data, schema=["index", "url", "skip"], orient="row")


def list_supported_jkp_factors(
    region: str = None, dataset: str = "factors"
) -> pl.DataFrame:
    """Return the regions and factors supported by Global Factor Data.

    Queries the live availability manifest of
    `Global Factor Data <https://jkpfactors.com/data>`_ and returns the
    regions and selectors that can be passed to 'download_data_jkp'.

    Parameters
    ----------
    region : str, optional
        A region or country code. If provided, the function returns
        the selectors (factor codes, or industry classifications when
        'dataset="industry"') available for that region. If 'None'
        (the default), it returns the available region codes.
    dataset : str, default 'factors'
        The Global Factor Data product to query, one of 'factors',
        'portfolios', or 'industry'.

    Returns
    -------
    pl.DataFrame
        When 'region' is 'None', a data frame with a single 'region'
        column listing the available region codes. When 'region' is
        provided, a data frame with a 'region' column and a 'factor'
        column listing the selectors (factor codes, or industry
        classifications when 'dataset="industry"') available for that
        region.

    Examples
    --------
    ```python
    from tidyfinance import list_supported_jkp_factors
    list_supported_jkp_factors()
    list_supported_jkp_factors('usa')
    list_supported_jkp_factors('usa', dataset='portfolios')
    ```
    """
    # Imported lazily to avoid a circular import: 'download_open_source'
    # imports 'list_supported_indexes' from this module at load time.
    from .download_open_source import _fetch_jkp_availability

    supported_datasets = ("factors", "portfolios", "industry")
    if dataset not in supported_datasets:
        raise ValueError(
            f"Unsupported dataset: {dataset!r}. "
            f"Supported datasets: {', '.join(supported_datasets)}."
        )

    try:
        availability = _fetch_jkp_availability()
    except Exception:
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame(schema={"region": pl.String})

    regions = list(availability.get(dataset, {}).keys())

    if region is None:
        return pl.DataFrame({"region": regions})

    if region not in regions:
        raise ValueError(
            f"Unsupported region: {region!r}. Use "
            "list_supported_jkp_factors() to see valid regions."
        )

    return pl.DataFrame(
        {
            "region": [region] * len(availability[dataset][region]),
            "factor": availability[dataset][region],
        }
    )


def list_tidy_finance_chapters() -> list:
    """Return the chapter slugs of the Tidy Finance book.

    Provides the URL-safe identifiers used to address chapters on the
    Tidy Finance website. The list can be passed to
    'open_tidy_finance_website' or formatted into other links.

    Returns
    -------
    list of str
        Chapter slugs in the order they appear in the book. Each slug
        corresponds to a chapter page at
        https://www.tidy-finance.org/chapters/<slug>.html.

    Examples
    --------
    ```python
    from tidyfinance import list_tidy_finance_chapters
    list_tidy_finance_chapters()
    ```
    """
    return [
        "setting-up-your-environment",
        "the-tidyfinance-package",
        "working-with-stock-returns",
        "modern-portfolio-theory",
        "capital-asset-pricing-model",
        "financial-statement-analysis",
        "discounted-cash-flow-analysis",
        "accessing-and-managing-financial-data",
        "wrds-crsp-and-compustat",
        "trace-and-fisd",
        "other-data-providers",
        "beta-estimation",
        "univariate-portfolio-sorts",
        "size-sorts-and-p-hacking",
        "value-and-bivariate-sorts",
        "replicating-fama-and-french-factors",
        "fama-macbeth-regressions",
        "fixed-effects-and-clustered-standard-errors",
        "difference-in-differences",
        "factor-selection-via-machine-learning",
        "option-pricing-via-machine-learning",
        "parametric-portfolio-policies",
        "constrained-optimization-and-backtesting",
        "wrds-dummy-data",
        "cover-and-logo-design",
        "clean-enhanced-trace",
        "proofs",
        "colophon",
    ]


def open_tidy_finance_website(chapter: str = None) -> None:
    """Open the Tidy Finance website or a specific chapter.

    If 'chapter' is omitted, the chapter overview of Tidy Finance is
    opened. Otherwise the URL for the
    requested chapter is constructed and opened. An unknown chapter
    name falls back to the main page.

    Parameters
    ----------
    chapter : str, optional
        Slug of the chapter to open (e.g. 'beta-estimation'). Must
        match an entry returned by 'list_tidy_finance_chapters'.

    Returns
    -------
    None
        The function is called for its side effect of launching the
        default browser at the appropriate URL.

    Examples
    --------
    ```python
    from tidyfinance import open_tidy_finance_website
    open_tidy_finance_website()
    open_tidy_finance_website('beta-estimation')
    ```
    """
    base_url = "https://www.tidy-finance.org/chapters/"

    if chapter:
        tidy_finance_chapters = list_tidy_finance_chapters()
        if chapter in tidy_finance_chapters:
            final_url = f"{base_url}{chapter}.html"
        else:
            final_url = base_url
    else:
        final_url = base_url

    webbrowser.open(final_url)


def winsorize(x, cut: float) -> np.ndarray:
    """Winsorize a numeric vector at symmetric quantiles.

    Replaces values below the lower 'cut' quantile and above the upper
    '1 - cut' quantile with the corresponding quantile boundaries. The
    length of the vector is preserved.

    Parameters
    ----------
    x : numpy.ndarray or polars.Series
        A numeric vector to winsorize. Inputs that are not already
        arrays are coerced via 'numpy.asarray'.
    cut : float
        Proportion of observations replaced at each tail. For example,
        'cut=0.05' clips the lowest and highest five percent. Must lie
        in '[0, 0.5]'.

    Returns
    -------
    numpy.ndarray
        Vector with the same length as 'x' in which extreme values have
        been replaced by the lower and upper quantile cutoffs.

    Examples
    --------
    ```python
    import numpy as np
    from tidyfinance import winsorize
    rng = np.random.default_rng(123)
    data = rng.standard_normal(100)
    winsorized = winsorize(data, 0.05)
    ```
    """
    if isinstance(x, pl.Series):
        x = x.to_numpy()
    if not isinstance(x, np.ndarray):
        x = np.asarray(x)

    if not (0 <= cut <= 0.5):
        raise ValueError("'cut' must be inside [0, 0.5].")

    if x.size == 0:
        return x

    x = np.asarray(x, dtype=float)
    lb, ub = _quantile(x, [cut, 1 - cut])
    return np.clip(x, lb, ub)


def trim(x, cut: float) -> np.ndarray:
    """Trim a numeric vector by setting extreme observations to NaN.

    Sets values below the lower 'cut' quantile and above the upper
    '1 - cut' quantile to NaN. The returned vector has the same length
    as the input, so it can be assigned back to a column.

    Parameters
    ----------
    x : numpy.ndarray or polars.Series
        A numeric vector to trim.
    cut : float
        Proportion of observations set to NaN at each tail. For
        example, 'cut=0.05' sets the lowest and highest five percent to
        NaN. Must lie in '[0, 0.5]'.

    Returns
    -------
    numpy.ndarray
        Float vector with the same length as 'x' in which the extreme
        observations are NaN. Missing values in 'x' stay missing.

    Examples
    --------
    ```python
    import numpy as np
    from tidyfinance import trim
    rng = np.random.default_rng(123)
    data = rng.standard_normal(100)
    trimmed = trim(data, 0.05)
    ```
    """
    if isinstance(x, pl.Series):
        x = x.to_numpy()
    if not isinstance(x, np.ndarray):
        x = np.asarray(x)

    if not (0 <= cut <= 0.5):
        raise ValueError("'cut' must be inside [0, 0.5].")

    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x

    lb, ub = _quantile(x, [cut, 1 - cut])
    return np.where((x < lb) | (x > ub), np.nan, x)
