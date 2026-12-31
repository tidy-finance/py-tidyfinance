"""Open-source data downloads for tidyfinance."""

import calendar
import csv
import datetime as dt
import io
import numbers
import os
import pathlib
import re
import tempfile
import time
import warnings
import zipfile

import numpy as np
import polars as pl
from curl_cffi import requests

from ._internal import (
    _deprecate_legacy_dataset,
    _inform,
    _parse_date,
    _transfrom_to_snake_case,
    _user_stacklevel,
    _validate_dates,
)
from .download_tidy_finance import _rate_limit_reset, _wait_for_rate_limit
from .supported_datasets import (
    _check_supported_dataset_ff,
    _determine_frequency_ff,
    _is_breakpoints_ff,
    _is_legacy_type_ff,
    _is_legacy_type_q,
    _parse_type_to_domain_dataset,
)
from .utilities import list_supported_indexes

# %% functions


def _fetch_csv(url: str, timeout: int = 60, **read_csv_kwargs) -> pl.DataFrame:
    """Fetch a CSV file over HTTP and parse it with polars.

    Parameters
    ----------
    url : str
        The URL of the CSV file.
    timeout : int, default 60
        Request timeout in seconds.
    **read_csv_kwargs
        Additional keyword arguments forwarded to 'polars.read_csv'.

    Returns
    -------
    pl.DataFrame
        The parsed CSV file.
    """
    response = requests.get(url, impersonate="chrome120", timeout=timeout)
    response.raise_for_status()
    return pl.read_csv(io.BytesIO(response.content), **read_csv_kwargs)


def _fetch_google_drive_csv(url: str, timeout: int = 120) -> pl.DataFrame:
    """Fetch a CSV file shared on Google Drive and parse it with polars.

    Google Drive answers with an HTML page instead of the file, e.g.,
    when the download quota of the file is exceeded. Such a page is
    rejected instead of being parsed as CSV.

    Parameters
    ----------
    url : str
        The Google Drive download URL of the CSV file.
    timeout : int, default 120
        Request timeout in seconds.

    Returns
    -------
    pl.DataFrame
        The parsed CSV file.

    Raises
    ------
    ValueError
        If Google Drive returns an HTML page instead of the CSV file.
    """
    response = requests.get(url, impersonate="chrome120", timeout=timeout)
    response.raise_for_status()

    content_type = response.headers.get("content-type") or ""
    if "text/html" in content_type:
        if "Quota exceeded" in response.text:
            raise ValueError(
                "The Google Drive download quota of the file is exceeded. "
                "Try again later, usually within 24 hours."
            )
        raise ValueError(
            "Google Drive returned an HTML page instead of a CSV."
        )

    # Missing values are written as "NA", and many columns hold nothing
    # else in the first rows, so the types are inferred from all rows.
    return pl.read_csv(
        io.BytesIO(response.content),
        null_values="NA",
        infer_schema_length=None,
    )


def _fetch_whitespace_table(
    url: str, names: list, timeout: int = 60
) -> pl.DataFrame:
    """Fetch a whitespace-delimited text file and parse it with polars.

    Lines starting with a percent sign are treated as comments and
    dropped; runs of whitespace within the remaining lines act as the
    field separator.

    Parameters
    ----------
    url : str
        The URL of the text file.
    names : list of str
        Column names assigned to the parsed fields.
    timeout : int, default 60
        Request timeout in seconds.

    Returns
    -------
    pl.DataFrame
        The parsed table with columns 'names'.
    """
    response = requests.get(url, impersonate="chrome120", timeout=timeout)
    response.raise_for_status()
    lines = [
        re.sub(r"\s+", ",", line.strip())
        for line in response.text.splitlines()
        if line.strip() and not line.lstrip().startswith("%")
    ]
    return pl.read_csv(
        io.BytesIO("\n".join(lines).encode("utf-8")),
        has_header=False,
        new_columns=names,
    )


def _get_available_famafrench_datasets():
    """
    Get the list of datasets available from the Fama/French data library.

    Returns
    -------
    list
        A list of valid dataset names for use with download_data_factors_ff.
    """
    ff_url = "http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    ff_url_prefix = "ftp/"
    ff_url_suffix = "_CSV.zip"
    try:
        from lxml.html import document_fromstring
    except Exception:
        raise ImportError(
            "Listing the Fama-French datasets requires the optional "
            "'lxml' package. Install it via "
            "'pip install tidyfinance[scraping]' or 'pip install lxml'."
        )

    response = requests.get(f"{ff_url}data_library.html")
    root = document_fromstring(response.content)

    datasets = [
        e.attrib["href"] for e in root.findall(".//a") if "href" in e.attrib
    ]
    datasets = [
        dataset_i
        for dataset_i in datasets
        if dataset_i.startswith(ff_url_prefix)
        and dataset_i.endswith(ff_url_suffix)
    ]
    datasets_list = list(
        map(lambda x: x[len(ff_url_prefix) : -len(ff_url_suffix)], datasets)
    )
    return datasets_list


def _breakpoints_col_names_ff(file_url: str) -> list[str] | None:
    """Column names of a Fama-French breakpoints file, or None.

    Breakpoints files have no usable column-name row: 'ME', 'OP',
    'INV', and 'Prior_2-12' are headerless, while 'BE-ME', 'E-P',
    'CF-P', and 'D-P' have a header that names only the first three of
    their columns. The columns are therefore named positionally:
    'date', the firm counts ('Count', or '<=0' and '>0' for ratios
    that can be non-positive), and the 20 percentile bins '0-5',
    '5-10', ..., '95-100'.
    """
    stem = file_url.rsplit("/", 1)[-1]
    if stem.endswith("_CSV.zip"):
        stem = stem[: -len("_CSV.zip")]
    if not stem.endswith("_Breakpoints"):
        return None
    ratio_stems = [f"{s}_Breakpoints" for s in ("BE-ME", "E-P", "CF-P", "D-P")]
    count_cols = ["<=0", ">0"] if stem in ratio_stems else ["Count"]
    bounds = list(range(0, 105, 5))
    bins = [f"{lo}-{hi}" for lo, hi in zip(bounds, bounds[1:])]
    return ["date"] + count_cols + bins


def _parse_ff_number(value: str):
    """Parse one CSV field as a number (None if invalid)."""
    try:
        return float(value)
    except ValueError:
        return None


def _parse_french_data_factors(
    text: str, col_names: list[str] | None = None
) -> pl.DataFrame:
    """Parse the first table of a Kenneth French CSV file.

    Kenneth French CSV files start with descriptive header lines, then
    contain one or more data tables of consecutive lines that start
    with a date key. This helper extracts the first such table. Most
    factor files carry a column-name row directly above the data (e.g.
    ',Mkt-RF,SMB,HML,RF'); files without one are read positionally and
    named 'date', 'V2', 'V3', ... If annual summary rows (4-digit keys)
    follow the periodic rows without a blank separator, they are
    dropped by keeping only the leading rows whose date-key width
    matches the first data row.

    Parameters
    ----------
    text : str
        Content of the unzipped CSV file.
    col_names : list of str, optional
        Column names. If supplied, any column-name row is ignored and
        the table is read positionally with these names (used for
        breakpoints files, see '_breakpoints_col_names_ff').

    Returns
    -------
    pl.DataFrame
        The first column, 'date', holds the date keys as strings; the
        remaining columns are Float64.
    """
    lines = text.splitlines()

    # Data rows begin with a date key, i.e. an optional run of spaces,
    # digits, and a comma. Requiring the comma keeps prose lines that
    # start with a digit (e.g. "1 month is skipped ...") out of the
    # table. The column-name row sits directly above the first such row.
    data_row = re.compile(r"^\s*([0-9]+)\s*,")
    is_data = [bool(data_row.match(line)) for line in lines]
    if not any(is_data):
        raise ValueError(
            "Could not locate a data table in the downloaded file."
        )
    first_data = is_data.index(True)
    last_data = first_data
    while last_data + 1 < len(lines) and is_data[last_data + 1]:
        last_data += 1

    # A column-name row sits directly above the data only when the
    # preceding line exists, is non-blank, and is comma-delimited.
    header_line = first_data - 1
    has_header = (
        header_line >= 0
        and lines[header_line].strip() != ""
        and "," in lines[header_line]
    )

    # Keep only the leading rows whose date-key width matches the first
    # data row, so monthly/daily tables never absorb annual rows.
    data_lines = lines[first_data : last_data + 1]
    key_width = [len(data_row.match(line).group(1)) for line in data_lines]
    n_keep = 0
    while n_keep < len(data_lines) and key_width[n_keep] == key_width[0]:
        n_keep += 1
    n_dropped = len(data_lines) - n_keep
    if n_dropped > 0:
        warnings.warn(
            f"Dropped {n_dropped} trailing "
            f"row{'s' if n_dropped > 1 else ''} with a different date-key "
            "width. These are usually annual summary rows appended to a "
            "periodic table.",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )
    rows = [
        [field.strip() for field in row]
        for row in csv.reader(data_lines[:n_keep])
    ]
    width = max(len(row) for row in rows)

    if col_names is not None:
        if width != len(col_names):
            raise ValueError(
                f"Expected {len(col_names)} columns in the downloaded "
                f"file, found {width}."
            )
        names = list(col_names)
    elif has_header:
        header = next(csv.reader([lines[header_line]]))
        width = max(width, len(header))
        names = [name.strip() for name in header]
        names += [f"V{j + 1}" for j in range(len(names), width)]
    else:
        names = [f"V{j + 1}" for j in range(width)]
    names[0] = "date"

    rows = [row + [""] * (width - len(row)) for row in rows]
    columns = {"date": pl.Series("date", [row[0] for row in rows])}
    for j, name in enumerate(names[1:], start=1):
        columns[name] = pl.Series(
            name,
            [_parse_ff_number(row[j]) for row in rows],
            dtype=pl.Float64,
        )
    return pl.DataFrame(columns)


def _famafrench_downloader(file_url, start_date=None, end_date=None):
    """Download a Kenneth French data ZIP and parse its first table.

    Parameters
    ----------
    file_url : str
        Path relative to the Kenneth French data library base URL,
        matching the 'file_url' column of '_FF_DATASETS' (e.g.,
        'ftp/F-F_Research_Data_Factors_CSV.zip').
    start_date : str, optional
        Filter the parsed table to dates >= 'start_date'.
    end_date : str, optional
        Filter the parsed table to dates <= 'end_date'.

    Returns
    -------
    pl.DataFrame
        The first parsed table in the archive, with a leading 'date'
        column. Factor files return columns such as 'Mkt-RF', 'SMB',
        'HML', 'RF'; breakpoint files return one column per percentile
        bin plus diagnostic columns ('<=0', '>0', 'Count') depending
        on the file. Monthly keys map to the first day of the month and
        annual keys to the year end. The Fama-French archives often
        contain several tables (value-weighted, equal-weighted, etc.);
        only the first is returned. Download the source ZIP directly if
        you need the others.
    """
    ff_url = "http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    resp = requests.get(ff_url + file_url, impersonate="chrome")
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_files = [
            name for name in zf.namelist() if name.lower().endswith(".csv")
        ]
        if not csv_files:
            raise ValueError("No CSV file found in the downloaded archive.")
        data_raw = zf.read(csv_files[0]).decode("latin1")

    df = _parse_french_data_factors(
        data_raw, col_names=_breakpoints_col_names_ff(file_url)
    )

    # Convert the integer date keys: YYYYMMDD (daily, weekly), YYYYMM
    # (monthly, first day of the month), or YYYY (annual, year end).
    keys = df.get_column("date")
    key_width = keys.str.len_chars()[0]
    suffix = {8: "", 6: "01", 4: "1231"}.get(key_width)
    if suffix is None:
        raise ValueError("Unrecognized integer date format in index.")
    df = df.with_columns(
        (pl.col("date") + suffix).str.to_date("%Y%m%d", strict=False)
    ).filter(pl.col("date").is_not_null())

    if start_date:
        df = df.filter(pl.col("date") >= _parse_date(start_date))
    if end_date:
        df = df.filter(pl.col("date") <= _parse_date(end_date))
    return df


def download_data_factors_ff(
    dataset: str = None,
    start_date: str = None,
    end_date: str = None,
    type: str = None,
) -> pl.DataFrame:
    """
    Download and process Fama-French factor data.

    Downloads and processes Fama-French factor data based on the
    specified dataset name and date range. The data is downloaded
    directly from Kenneth French's data library and processed into a
    structured format, including date conversion, scaling of factor
    values, and filtering by the specified date range.

    If there are multiple tables in the raw Fama-French data (e.g.,
    value-weighted and equal-weighted returns), the function only
    returns the first table because these are the most popular. Download
    the source ZIP archive directly if you need less commonly used
    tables.

    Parameters
    ----------
    dataset : str
        The name of the Fama-French dataset to download (e.g.,
        'Fama/French 3 Factors').
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    type : str, optional
        Deprecated. Use 'dataset' instead. If supplied, the value is
        translated to a dataset name via 'list_supported_datasets' and
        a DeprecationWarning is emitted.

    Returns
    -------
    pl.DataFrame
        A data frame with processed factor data, including the date,
        risk-free rate, market excess return, and other factors,
        filtered by the specified date range.

    References
    ----------
    Fama, E. F., and French, K. R. (1993). Common risk factors in the
    returns on stocks and bonds. Journal of Financial Economics,
    33(1), 3-56. https://doi.org/10.1016/0304-405X(93)90023-5

    Fama, E. F., and French, K. R. (2015). A five-factor asset pricing
    model. Journal of Financial Economics, 116(1), 1-22.
    https://doi.org/10.1016/j.jfineco.2014.10.010

    Carhart, M. M. (1997). On persistence in mutual fund performance.
    Journal of Finance, 52(1), 57-82.
    https://doi.org/10.1111/j.1540-6261.1997.tb03808.x

    Examples
    --------
    ```python
    from tidyfinance import download_data_factors_ff
    download_data_factors_ff(
        'Fama/French 3 Factors', '2000-01-01', '2020-12-31'
    )
    download_data_factors_ff(
        '10 Industry Portfolios', '2000-01-01', '2020-12-31'
    )
    ```
    """
    if type is not None:
        warnings.warn(
            "The 'type' argument is deprecated. Use 'dataset' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        _, dataset = _parse_type_to_domain_dataset(type)

    if dataset is not None and _is_legacy_type_ff(dataset):
        _, replacement = _parse_type_to_domain_dataset(dataset)
        _deprecate_legacy_dataset(dataset, replacement)
        dataset = replacement

    if dataset is None:
        raise ValueError("Argument 'dataset' is required.")

    file_url = _check_supported_dataset_ff(dataset)

    start_date, end_date = _validate_dates(start_date, end_date)

    frequency = _determine_frequency_ff(dataset)
    if frequency not in ("daily", "weekly", "monthly"):
        raise ValueError(
            "This dataset has neither daily, weekly, nor monthly frequency."
        )

    try:
        raw_downloaded = _famafrench_downloader(
            file_url, start_date=start_date, end_date=end_date
        )
        value_cols = raw_downloaded.columns[1:]
        raw_downloaded = raw_downloaded.with_columns(
            [
                pl.when((pl.col(c) == -99.99) | (pl.col(c) == -999))
                .then(None)
                .otherwise(pl.col(c))
                .alias(c)
                for c in value_cols
                if raw_downloaded.schema[c].is_numeric()
            ]
        )
        if not _is_breakpoints_ff(dataset):
            raw_downloaded = raw_downloaded.with_columns(
                [pl.col(c) / 100 for c in value_cols]
            )
        raw_data = raw_downloaded.rename(
            {
                c: (
                    c.lower()
                    .replace("-rf", "_excess")
                    .replace("rf", "risk_free")
                )
                for c in raw_downloaded.columns
            }
        )
        raw_data = raw_data.select(
            ["date"] + [col for col in raw_data.columns if col != "date"]
        )
        return raw_data
    except Exception as e:
        warnings.warn(
            f"Returning an empty dataset due to a download or parsing failure: {e}",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()


def download_data_factors_q(
    dataset: str = None,
    start_date: str = None,
    end_date: str = None,
    type: str = None,
    url: str = "https://global-q.org/uploads/1/2/2/6/122679606/",
) -> pl.DataFrame:
    """
    Download and process Global Q factor data.

    Downloads and processes Global Q factor data based on the specified
    dataset, date range, and source URL. The processing includes date
    conversion, renaming variables to a standardized format, scaling
    factor values, and filtering by the specified date range.

    Parameters
    ----------
    dataset : str
        The name of the dataset to download. Recognized prefixes are
        'q5_factors_daily', 'q5_factors_weekly', 'q5_factors_weekly_w2w',
        'q5_factors_monthly', 'q5_factors_quarterly', and
        'q5_factors_annual'. Pass an explicit year suffix to pin the
        vintage (e.g., 'q5_factors_daily_2024'). If only the bare
        prefix is supplied, the 2024 vintage is appended as a default;
        any other dataset without a recognized prefix raises
        'ValueError'.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    type : str, optional
        Deprecated. Use 'dataset' instead. If supplied, the value is
        translated to a dataset name via 'list_supported_datasets' and
        a DeprecationWarning is emitted.
    url : str, optional
        The base URL from which to download the dataset files.

    Returns
    -------
    pl.DataFrame
        A data frame with processed factor data, including the date,
        risk-free rate, market excess return, and other factors,
        filtered by the specified date range.

    Examples
    --------
    ```python
    from tidyfinance import download_data_factors_q
    download_data_factors_q(
        'q5_factors_daily_2024', '2020-01-01', '2020-12-31'
    )
    download_data_factors_q('q5_factors_annual_2024')
    ```
    """
    if type is not None:
        warnings.warn(
            "The 'type' argument is deprecated. Use 'dataset' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        _, dataset = _parse_type_to_domain_dataset(type)

    if dataset is not None and _is_legacy_type_q(dataset):
        _, replacement = _parse_type_to_domain_dataset(dataset)
        _deprecate_legacy_dataset(dataset, replacement)
        dataset = replacement

    if dataset is None:
        raise ValueError("Argument 'dataset' is required.")

    start_date, end_date = _validate_dates(start_date, end_date)

    valid_prefixes = [
        "q5_factors_daily_",
        "q5_factors_weekly_w2w_",
        "q5_factors_weekly_",
        "q5_factors_monthly_",
        "q5_factors_quarterly_",
        "q5_factors_annual_",
    ]
    base_prefixes = [p.rstrip("_") for p in valid_prefixes]
    if any(dataset == p for p in base_prefixes):
        dataset = f"{dataset}_2024"
    elif not any(dataset.startswith(p) for p in valid_prefixes):
        raise ValueError(
            f"Unsupported dataset: '{dataset}'. Dataset name"
            " must include the year, e.g. 'q5_factors_daily_2024'."
        )
    try:
        raw_data = _fetch_csv(
            f"{url}{dataset}.csv", truncate_ragged_lines=True
        )
        raw_data = raw_data.rename(
            {c: c.lower().replace("r_", "") for c in raw_data.columns}
        ).rename({"f": "risk_free", "mkt": "mkt_excess"}, strict=False)
    except Exception as e:
        raise ValueError(
            f"Could not download or parse dataset '{dataset}': {e}"
        ) from e

    if "monthly" in dataset:
        raw_data = raw_data.with_columns(
            pl.date(pl.col("year"), pl.col("month"), 1).alias("date")
        ).drop(["year", "month"])
    if "weekly" in dataset:
        raw_data = raw_data.with_columns(
            pl.date(
                pl.col("year"), pl.col("month"), pl.col("day")
            ).alias("date")
        ).drop(["year", "month", "day"])
    if "annual" in dataset:
        raw_data = raw_data.with_columns(
            pl.date(pl.col("year"), 1, 1).alias("date")
        ).drop("year")

    date_dtype = raw_data.schema["date"]
    if date_dtype == pl.String:
        raw_data = raw_data.with_columns(
            pl.col("date").str.replace_all("-", "").str.to_date("%Y%m%d")
        )
    elif date_dtype.is_integer():
        raw_data = raw_data.with_columns(
            pl.col("date").cast(pl.String).str.to_date("%Y%m%d")
        )
    elif date_dtype != pl.Date:
        raw_data = raw_data.with_columns(pl.col("date").cast(pl.Date))

    raw_data = raw_data.with_columns(
        [pl.col(c) / 100 for c in raw_data.columns if c != "date"]
    )

    if start_date and end_date:
        raw_data = raw_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

    raw_data = raw_data.select(
        ["date"] + [col for col in raw_data.columns if col != "date"]
    )
    return raw_data


def download_data_macro_predictors(
    dataset: str = None,
    start_date: str = None,
    end_date: str = None,
    type: str = None,
    sheet_id: str = "1bM7vCWd3WOt95Sf9qjLPZjoiafgF_8EG",
) -> pl.DataFrame:
    """
    Download and process macro predictor data.

    Downloads and processes macroeconomic predictor data based on the
    specified dataset (monthly, quarterly, or annual), date range, and
    source URL. The function downloads the data from a Google Sheets
    export link and processes the raw data into a structured format,
    calculating additional financial metrics and filtering by the
    specified date range.

    Parameters
    ----------
    dataset : str
        The dataset to download. Accepts 'monthly', 'quarterly', or
        'annual'.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    type : str, optional
        Deprecated. Use 'dataset' instead. If supplied, a leading
        'macro_predictors_' prefix is stripped (e.g.,
        'macro_predictors_monthly' becomes 'monthly') and a
        DeprecationWarning is emitted.
    sheet_id : str, optional
        The Google Sheets ID from which to download the dataset, with
        the default '1bM7vCWd3WOt95Sf9qjLPZjoiafgF_8EG'.

    Returns
    -------
    pl.DataFrame
        A data frame with processed data, filtered by the specified
        date range and including financial metrics. 'rp_div' is the
        future excess market return: the log return of the index with
        dividends in the next period minus the log risk-free rate of
        the next period, 'log(1 + Rfree)'.

    References
    ----------
    Welch, I., and Goyal, A. (2008). A comprehensive look at the
    empirical performance of equity premium prediction. Review of
    Financial Studies, 21(4), 1455-1508.
    https://doi.org/10.1093/rfs/hhm014

    Examples
    --------
    ```python
    from tidyfinance import download_data_macro_predictors
    download_data_macro_predictors('monthly')
    download_data_macro_predictors(
        'quarterly', '2000-01-01', '2020-12-31'
    )
    ```
    """
    if type is not None:
        warnings.warn(
            "The 'type' argument is deprecated. Use 'dataset' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        dataset = re.sub(r"^macro_predictors_", "", type)

    if dataset is not None and dataset.startswith("macro_predictors_"):
        replacement = re.sub(r"^macro_predictors_", "", dataset)
        _deprecate_legacy_dataset(dataset, replacement)
        dataset = replacement

    if dataset is None:
        raise ValueError("Argument 'dataset' is required.")

    start_date, end_date = _validate_dates(start_date, end_date)

    if dataset in ["monthly", "quarterly", "annual"]:
        try:
            macro_sheet_url = (
                "https://docs.google.com/spreadsheets/d/"
                f"{sheet_id}/gviz/tq?tqx=out:csv&sheet="
                f"{dataset.capitalize()}"
            )
            raw_data = _fetch_csv(macro_sheet_url, infer_schema_length=0)
        except Exception as e:
            warnings.warn(
                f"Returning an empty dataset due to a download or parsing failure: {e}",
                UserWarning,
                stacklevel=2,
            )
            return pl.DataFrame()
    else:
        raise ValueError(
            f"Unsupported dataset: {dataset!r}. "
            "Use 'monthly', 'quarterly', or 'annual'."
        )

    if dataset == "monthly":
        raw_data = raw_data.with_columns(
            (pl.col("yyyymm").cast(pl.String) + "01")
            .str.to_date("%Y%m%d")
            .alias("date")
        ).drop("yyyymm")
    if dataset == "quarterly":
        raw_data = raw_data.with_columns(
            pl.date(
                pl.col("yyyyq").cast(pl.String).str.slice(0, 4).cast(pl.Int32),
                pl.col("yyyyq").cast(pl.String).str.slice(4, 1).cast(pl.Int32)
                * 3
                - 2,
                1,
            ).alias("date")
        ).drop("yyyyq")
    if dataset == "annual":
        raw_data = raw_data.with_columns(
            pl.date(pl.col("yyyy").cast(pl.Int32), 1, 1).alias("date")
        ).drop("yyyy")

    # Coerce string columns (e.g. with thousands separators) to numbers.
    raw_data = raw_data.with_columns(
        [
            pl.col(c).str.replace_all(",", "").cast(pl.Float64, strict=False)
            for c, dtype in raw_data.schema.items()
            if dtype == pl.String
        ]
    )

    raw_data = (
        raw_data.with_columns(
            (pl.col("Index") + pl.col("D12")).alias("IndexDiv")
        )
        .with_columns(
            pl.col("IndexDiv").log().diff().alias("logret"),
            pl.col("D12").log().alias("log_d12"),
            pl.col("E12").log().alias("log_e12"),
        )
        .with_columns(
            # Future excess market return: next period's log return
            # minus next period's log risk-free rate.
            (pl.col("logret") - (pl.col("Rfree") + 1).log())
            .shift(-1)
            .alias("rp_div"),
            (pl.col("log_d12") - pl.col("Index").log()).alias("dp"),
            (pl.col("log_d12") - pl.col("Index").shift(1).log()).alias("dy"),
            (pl.col("log_e12") - pl.col("Index").log()).alias("ep"),
            (pl.col("log_d12") - pl.col("log_e12")).alias("de"),
            (pl.col("lty") - pl.col("tbl")).alias("tms"),
            (pl.col("BAA") - pl.col("AAA")).alias("dfy"),
        )
    )

    raw_data = raw_data.select(
        [
            "date",
            "rp_div",
            "dp",
            "dy",
            "ep",
            "de",
            "svar",
            "b/m",
            "ntis",
            "tbl",
            "lty",
            "ltr",
            "tms",
            "dfy",
            "infl",
        ]
    )
    raw_data = raw_data.rename(
        {col: col.replace("/", "") for col in raw_data.columns}
    )
    raw_data = raw_data.with_columns(
        [
            pl.col(c).fill_nan(None)
            for c, dtype in raw_data.schema.items()
            if dtype in (pl.Float32, pl.Float64)
        ]
    ).drop_nulls()

    if start_date and end_date:
        raw_data = raw_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

    return raw_data


# Indexes whose holdings all trade on one exchange, which iShares'
# fund documents do not state.
_WORKBOOK_INDEX_EXCHANGES = {
    "DAX": "Xetra",
    "MDAX": "Xetra",
    "TecDAX": "Xetra",
    "FTSE 100": "London Stock Exchange",
    "Nikkei 225": "Tokyo Stock Exchange",
    "Nasdaq 100": "NASDAQ",
}

# Currencies with a single main exchange in Europe.
_WORKBOOK_CURRENCY_EXCHANGES = {
    "GBP": "London Stock Exchange",
    "CHF": "SIX Swiss Exchange",
    "SEK": "Stockholm Stock Exchange",
    "NOK": "Oslo Stock Exchange",
    "DKK": "Nasdaq Copenhagen",
    "PLN": "Warsaw Stock Exchange",
}


def _read_spreadsheetml_rows(text: str, sheet: str) -> list:
    """
    Read the rows of a sheet of an Excel 2003 XML workbook.

    Parses the rows with regular expressions instead of an XML parser,
    as iShares does not escape all ampersands in its workbooks.

    Parameters
    ----------
    text : str
        The workbook as text.
    sheet : str
        The name of the sheet.

    Returns
    -------
    list of list of str
        One list of cell values per row, or an empty list if the sheet
        does not exist.
    """
    worksheet = re.search(
        rf'<ss:Worksheet ss:Name="{re.escape(sheet)}".*?</ss:Worksheet>',
        text,
        flags=re.DOTALL,
    )
    if worksheet is None:
        return []

    # '&amp;' comes last, so '&amp;lt;' becomes '&lt;' and not '<'.
    entities = {
        "&lt;": "<",
        "&gt;": ">",
        "&quot;": '"',
        "&apos;": "'",
        "&amp;": "&",
    }
    rows = []
    for row in re.findall(
        r"<ss:Row[^>]*>.*?</ss:Row>", worksheet.group(0), flags=re.DOTALL
    ):
        values = []
        for cell in re.findall(
            r"<ss:Cell[^>]*>.*?</ss:Cell>|<ss:Cell[^>]*/>",
            row,
            flags=re.DOTALL,
        ):
            data = re.search(
                r"<ss:Data[^>]*>(.*?)</ss:Data>", cell, flags=re.DOTALL
            )
            value = data.group(1) if data else ""
            for entity, character in entities.items():
                value = value.replace(entity, character)
            values.append(value.strip())
        rows.append(values)
    return rows


def _read_ishares_workbook(text: str, index: str = None) -> pl.DataFrame:
    """
    Read the holdings of an iShares fund workbook.

    Reads the sheet 'Positionen' of the Excel 2003 XML workbook that
    iShares serves for its European funds. The workbook has no location
    or exchange of the holdings. For indexes listed on one exchange,
    the exchange is set from 'index'; otherwise it is derived from the
    currency where the currency has a single main exchange in Europe.

    Parameters
    ----------
    text : str
        The workbook as text.
    index : str, optional
        The name of the index.

    Returns
    -------
    pl.DataFrame
        The equity holdings with the columns 'symbol', 'name',
        'location', 'exchange', and '.currency'.

    Raises
    ------
    ValueError
        If the sheet has no header row with 'Emittententicker'.
    """
    rows = _read_spreadsheetml_rows(text, "Positionen")
    header = next(
        (i for i, row in enumerate(rows) if "Emittententicker" in row), None
    )
    if header is None:
        raise ValueError("Unknown column format in downloaded data.")

    columns = rows[header]
    body = [row for row in rows[header + 1 :] if len(row) == len(columns)]
    holdings = pl.DataFrame(
        body, schema={col: pl.String for col in columns}, orient="row"
    )

    # Some funds also hold other funds with asset class 'Aktien'; only
    # the type, where given, tells them apart.
    holdings = holdings.filter(pl.col("Anlageklasse") == "Aktien")
    if "Art" in columns:
        holdings = holdings.filter(pl.col("Art") == "EQUITY")

    currency = holdings["Marktwährung"].to_list()
    if index in _WORKBOOK_INDEX_EXCHANGES:
        exchange = [_WORKBOOK_INDEX_EXCHANGES[index]] * len(currency)
    else:
        exchange = [_WORKBOOK_CURRENCY_EXCHANGES.get(c) for c in currency]

    return pl.DataFrame(
        {
            "symbol": holdings["Emittententicker"],
            "name": holdings["Name"],
            "location": [None] * len(currency),
            "exchange": exchange,
            ".currency": currency,
        },
        schema={
            "symbol": pl.String,
            "name": pl.String,
            "location": pl.String,
            "exchange": pl.String,
            ".currency": pl.String,
        },
    )


def download_data_constituents(index: str = None, path=None) -> pl.DataFrame:
    """
    Download constituent data for a given stock index.

    Downloads and processes the constituent data for a specified
    financial index. The data is fetched from a remote CSV file,
    filtered, and cleaned to provide relevant information about
    constituents. The function retrieves the URL of the CSV file for
    the specified index from ETF sites, sends an HTTP GET request to
    download the file, and processes the CSV to extract equity
    constituents.

    Parameters
    ----------
    index : str, optional
        Name of the financial index for which to download constituent
        data. Must be one of the supported indexes listed by
        'list_supported_indexes'. Optional when 'path' is given.
    path : str or os.PathLike, optional
        Path to a local iShares or BlackRock holdings CSV or iShares
        fund document (an Excel 2003 XML workbook), as saved from the
        fund's web page, to read instead of downloading. 'index' is
        optional in this case; when given, rows whose name contains the
        index name are dropped.

    Returns
    -------
    pl.DataFrame
        A data frame with five columns:

        - 'symbol': the ticker symbol of the equity constituent.
        - 'name': the name of the equity constituent.
        - 'location': the location where the company is based. Missing
          for the European iShares funds, whose fund documents do not
          state it.
        - 'exchange': the exchange where the equity is traded. For the
          European iShares funds, it is set from the index for indexes
          listed on one exchange and otherwise derived from the
          currency; it is missing where the currency, such as EUR, does
          not point to one exchange.
        - 'currency': the currency in which the equity is traded,
          derived from the exchange or, for the European iShares funds,
          as stated in the fund document.

        The data frame is filtered to exclude non-equity entries,
        blacklisted symbols, empty names, entries containing 'CASH',
        and, when 'index' is given, entries containing the index name.

    Examples
    --------
    ```python
    from tidyfinance import download_data
    download_data('Index Constituents', index='S&P 500')
    download_data('Index Constituents', path='IVV_holdings.csv')
    ```
    """
    symbol_blacklist = {"", "-", "USD", "GXU4", "EUR", "MARGIN_EUR", "MLIFT"}
    if index is None and path is None:
        raise ValueError(
            "Pass 'index' to download constituents or 'path' to read a "
            "holdings file, e.g. download_data(domain='Index Constituents', "
            "path='holdings.csv')."
        )

    if path is not None:
        raw = pathlib.Path(path).read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    else:
        supported_indexes = list_supported_indexes()
        if index not in supported_indexes["index"].to_list():
            raise ValueError(
                f"The index '{index}' is not supported. "
                f"Supported indexes: {', '.join(supported_indexes['index'])}"
            )

        index_row = supported_indexes.filter(pl.col("index") == index)
        url = index_row.get_column("url").item()
        response = requests.get(url, impersonate="chrome120")

        if response.status_code != 200:
            raise ValueError(
                f"Failed to download data for index {index} from {url}. "
                "The provider may have moved the file. As a fallback, "
                "download the holdings CSV from the fund's web page in your "
                "browser and pass it via 'path', e.g. download_data("
                "domain='Index Constituents', path='holdings.csv')."
            )
        text = response.text

    # iShares answers a moved or retired holdings link with a web page,
    # not an error, which would otherwise be parsed as a table.
    if re.match(r"\s*<(!doctype html|html)", text, flags=re.IGNORECASE):
        if path is None:
            raise ValueError(
                f"Got a web page instead of the holdings CSV for index "
                f"{index} from {url}. iShares changed its website in "
                "December 2026 and no longer serves this file at that "
                "address. Download the holdings CSV from the fund's web "
                "page in your browser and pass it via 'path', e.g. "
                "download_data(domain='Index Constituents', "
                "path='holdings.csv')."
            )
        raise ValueError(f"{path} is a web page, not a holdings CSV.")

    # iShares' European funds are Excel 2003 XML workbooks
    # (SpreadsheetML) with the holdings in the sheet 'Positionen'.
    is_workbook = "<ss:Workbook" in text
    if is_workbook:
        df = _read_ishares_workbook(text, index)
    else:
        # Find the header row instead of skipping a fixed number of rows.
        lines = text.splitlines()
        start = next(
            (
                i
                for i, line in enumerate(lines)
                if "Anlageklasse" in line or "Asset Class" in line
            ),
            None,
        )
        if start is None:
            raise ValueError("Unknown column format in downloaded data.")

        df = pl.read_csv(
            "\n".join(lines[start:]).encode("utf-8"),
            truncate_ragged_lines=True,
            infer_schema_length=None,
        )

        if "Anlageklasse" in df.columns:
            df = df.filter(pl.col("Anlageklasse") == "Aktien").select(
                pl.col("Emittententicker").alias("symbol"),
                pl.col("Name").alias("name"),
                pl.col("Standort").alias("location"),
                pl.col("Börse").alias("exchange"),
            )
        elif "Asset Class" in df.columns:
            # iShares' US files also list swaps and warrants with asset
            # class "Equity"; only their type tells them apart from the
            # stocks.
            if "Type" in df.columns:
                df = df.filter(pl.col("Type") == "EQUITY")
            df = df.filter(pl.col("Asset Class") == "Equity").select(
                pl.col("Ticker").alias("symbol"),
                pl.col("Name").alias("name"),
                pl.col("Location").alias("location"),
                pl.col("Exchange").alias("exchange"),
            )
        else:
            raise ValueError("Unknown column format in downloaded data.")

    df = df.with_columns(pl.col("symbol").cast(pl.String).str.strip_chars())
    df = df.filter(~pl.col("symbol").is_in(list(symbol_blacklist)))
    df = df.filter(pl.col("name") != "")
    if index:
        df = df.filter(
            ~pl.col("name").str.contains(f"(?i){index}").fill_null(False)
        )
    df = df.filter(~pl.col("name").str.contains("(?i)CASH").fill_null(False))
    if index:
        index_no_space = re.sub(r"\s+", "", index).lower()
        df = df.filter(
            ~pl.col("name")
            .str.to_lowercase()
            .str.contains(index_no_space)
            .fill_null(False)
        )

    df = df.with_columns(
        pl.when(pl.col("name") == "NATIONAL BANK OF CANADA")
        .then(pl.lit("NA"))
        .otherwise(pl.col("symbol"))
        .alias("symbol")
    )
    df = df.with_columns(
        pl.col("symbol")
        .str.replace_all(" ", "-", literal=True)
        .str.replace_all("/", "-", literal=True)
    )

    exchange_suffixes = {
        "Xetra": ".DE",
        "Deutsche Börse AG": ".DE",
        "Boerse Berlin": ".BE",
        "Borsa Italiana": ".MI",
        "Nyse Euronext - Euronext Paris": ".PA",
        "Euronext Amsterdam": ".AS",
        "Nasdaq Omx Helsinki Ltd.": ".HE",
        "Singapore Exchange": ".SI",
        "Asx - All Markets": ".AX",
        "London Stock Exchange": ".L",
        "SIX Swiss Exchange": ".SW",
        "Tel Aviv Stock Exchange": ".TA",
        "Tokyo Stock Exchange": ".T",
        "Hong Kong Stock Exchange": ".HK",
        "Toronto Stock Exchange": ".TO",
        "Euronext Brussels": ".BR",
        "Euronext Lisbon": ".LS",
        "Bovespa": ".SA",
        "Mexican Stock Exchange": ".MX",
        "Stockholm Stock Exchange": ".ST",
        "Nasdaq Copenhagen": ".CO",
        "Warsaw Stock Exchange": ".WA",
        "Oslo Stock Exchange": ".OL",
        "Johannesburg Stock Exchange": ".J",
        "Korea Exchange": ".KS",
        "Shanghai Stock Exchange": ".SS",
        "Shenzhen Stock Exchange": ".SZ",
        # As iShares' US holdings files spell them.
        "Deutsche Boerse Xetra": ".DE",
        "Hong Kong Exchanges And Clearing Ltd": ".HK",
        "Nyse Euronext - Euronext Brussels": ".BR",
        "Nyse Euronext - Euronext Lisbon": ".LS",
        "XBSP": ".SA",
        "Bolsa Mexicana De Valores": ".MX",
        "Oslo Bors Asa": ".OL",
        "Korea Exchange (Stock Market)": ".KS",
    }
    df = df.with_columns(
        (
            pl.col("symbol")
            # A missing exchange, as in the fund documents, gets no suffix.
            + pl.col("exchange")
            .replace_strict(exchange_suffixes, default="")
            .fill_null("")
        ).alias("symbol")
    )
    df = df.with_columns(
        pl.col("symbol").str.replace_all("..", ".", literal=True)
    )

    currency_map = {
        "Xetra": "EUR",
        "Deutsche Börse AG": "EUR",
        "Boerse Berlin": "EUR",
        "Borsa Italiana": "EUR",
        "Nyse Euronext - Euronext Paris": "EUR",
        "Euronext Amsterdam": "EUR",
        "Nasdaq Omx Helsinki Ltd.": "EUR",
        "Euronext Brussels": "EUR",
        "Euronext Lisbon": "EUR",
        "Singapore Exchange": "SGD",
        "Asx - All Markets": "AUD",
        "London Stock Exchange": "GBP",
        "SIX Swiss Exchange": "CHF",
        "Tel Aviv Stock Exchange": "ILS",
        "Tokyo Stock Exchange": "JPY",
        "Hong Kong Stock Exchange": "HKD",
        "Toronto Stock Exchange": "CAD",
        "Bovespa": "BRL",
        "Mexican Stock Exchange": "MXN",
        "Stockholm Stock Exchange": "SEK",
        "Nasdaq Copenhagen": "DKK",
        "Warsaw Stock Exchange": "PLN",
        "Oslo Stock Exchange": "NOK",
        "Johannesburg Stock Exchange": "ZAR",
        "Korea Exchange": "KRW",
        "Shanghai Stock Exchange": "CNY",
        "Shenzhen Stock Exchange": "CNY",
        # As iShares' US holdings files spell them.
        "Deutsche Boerse Xetra": "EUR",
        "Hong Kong Exchanges And Clearing Ltd": "HKD",
        "Nyse Euronext - Euronext Brussels": "EUR",
        "Nyse Euronext - Euronext Lisbon": "EUR",
        "XBSP": "BRL",
        "Bolsa Mexicana De Valores": "MXN",
        "Oslo Bors Asa": "NOK",
        "Korea Exchange (Stock Market)": "KRW",
    }
    df = df.with_columns(
        pl.col("exchange")
        .replace_strict(currency_map, default="USD")
        .alias("currency")
    )

    # Workbooks state the currency of each holding, which is more precise
    # than the one derived from the exchange.
    if is_workbook:
        df = df.with_columns(pl.col(".currency").alias("currency")).drop(
            ".currency"
        )
        n_unknown = df.filter(
            pl.col("exchange").is_null() & (pl.col("currency") != "USD")
        ).height
        if n_unknown > 0:
            plural = n_unknown != 1
            _inform(
                "iShares does not state the exchange of each holding, so "
                f"{n_unknown} symbol{'s' if plural else ''} traded in "
                f"currencies such as EUR {'have' if plural else 'has'} no "
                "exchange and no Yahoo Finance suffix."
            )

    return df


def download_data_fred(
    series: str | list,
    start_date: str = None,
    end_date: str = None,
) -> pl.DataFrame:
    """
    Download and process data from FRED.

    Downloads a specified data series from the Federal Reserve
    Economic Data (FRED) website, processes the data, and returns it
    as a data frame. The function constructs the URL based on the
    provided FRED series ID, performs an HTTP GET request to download
    the data in CSV format, and processes it to a tidy data frame
    format. The resulting data frame includes the date, value, and the
    series ID.

    Parameters
    ----------
    series : str or list of str
        A character vector specifying the FRED series ID(s) to
        download (e.g., 'GDP', ['GDP', 'UNRATE']).
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.

    Returns
    -------
    pl.DataFrame
        A data frame containing the processed data with three columns:

        - 'date': the date corresponding to the data point.
        - 'series': the FRED series ID corresponding to the data.
        - 'value': the value of the data series at that date.

    Examples
    --------
    ```python
    from tidyfinance import download_data_fred
    download_data_fred('CPIAUCNS')
    download_data_fred(['GDP', 'CPIAUCNS'], '2010-01-01', '2010-12-31')
    ```
    """
    if isinstance(series, str):
        series = [series]
    start_date, end_date = _validate_dates(start_date, end_date)
    empty_schema = {"date": pl.Date, "series": pl.String, "value": pl.Float64}
    fred_data = []
    for s in series:
        urls = [
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}",
            f"https://fred.stlouisfed.org/series/{s}/downloaddata/{s}.csv",
        ]
        headers = {
            "Accept": "text/csv,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }
        success = False
        for url in urls:
            for attempt in range(3):
                try:
                    response = requests.get(
                        url,
                        headers=headers,
                        impersonate="chrome110",
                        timeout=30,
                    )
                    response.raise_for_status()
                except Exception:
                    if attempt < 2:
                        time.sleep(1 * (attempt + 1))
                    continue

                try:
                    parsed = pl.read_csv(
                        response.text.encode("utf-8"), infer_schema_length=0
                    )
                    parsed = parsed.rename(
                        {c: c.strip().lower() for c in parsed.columns}
                    )
                    date_col = [c for c in parsed.columns if "date" in c][0]
                    value_col = [
                        c for c in parsed.columns if "date" not in c
                    ][0]
                    raw_data = parsed.select(
                        pl.col(date_col)
                        .str.to_date(strict=False)
                        .alias("date"),
                        pl.lit(s).alias("series"),
                        pl.col(value_col)
                        .cast(pl.Float64, strict=False)
                        .alias("value"),
                    )
                    fred_data.append(raw_data)
                    success = True
                    break
                except Exception:
                    break

            if success:
                break

        if not success:
            warnings.warn(
                f"Failed to retrieve data for series {s}",
                UserWarning,
                stacklevel=2,
            )
            fred_data.append(pl.DataFrame(schema=empty_schema))

    fred_data = pl.concat(fred_data, how="vertical")
    if start_date and end_date:
        fred_data = fred_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )
    return fred_data


_FRED_MD_BASE = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md"

# Per-dataset spec: subdirectory, individual-vintage filename suffix
# ('md'/'qd'), and full-history archive routing ranges (first, last, zip
# url). A specific historical vintage is extracted from whichever
# archive covers it; more recent vintages are hosted individually. The
# clean Sitecore media path resolves without the rotating
# '?sc_lang=&hash=' cache-buster query string.
_FRED_MD_SPEC = {
    "FRED-MD": {
        "sub": "monthly",
        "suffix": "md",
        "archives": [
            ("1999-01", "2014-12", f"{_FRED_MD_BASE}/historical_fred-md.zip"),
            (
                "2015-01",
                "2024-12",
                f"{_FRED_MD_BASE}/historical-vintages-of-fred-md-2015-01-to-2024-12.zip",
            ),
        ],
    },
    "FRED-QD": {
        "sub": "quarterly",
        "suffix": "qd",
        "archives": [
            (
                "2018-05",
                "2024-12",
                f"{_FRED_MD_BASE}/historical-vintages-of-fred-qd-2018-05-to-2024-12.zip",
            ),
        ],
    },
}

# Vintage labels embedded in archived filenames: 'YYYY-MM' or 'YYYYmMM'.
_VINTAGE_DASH = re.compile(r"(\d{4})-(\d{2})")
_VINTAGE_M = re.compile(r"(\d{4})m(\d{1,2})")


def _apply_fred_md_tcode(x: np.ndarray, code: int) -> np.ndarray:
    """Apply a McCracken-Ng stationarity transform (tcode 1-7) to a
    level series.

    1 level, 2 diff, 3 diff^2, 4 log, 5 dlog, 6 dlog^2,
    7 diff(x_t/x_{t-1} - 1). All are causal (use only current and past
    values).
    """
    x = np.asarray(x, dtype=float)
    if code == 1:
        return x
    if code == 2:
        return np.append(np.nan, np.diff(x))
    if code == 3:
        return np.append([np.nan, np.nan], np.diff(x, n=2))
    if code == 4:
        return np.log(x)
    if code == 5:
        return np.append(np.nan, np.diff(np.log(x)))
    if code == 6:
        return np.append([np.nan, np.nan], np.diff(np.log(x), n=2))
    if code == 7:
        g = np.append(np.nan, x[1:] / x[:-1] - 1.0)
        return np.append(np.nan, np.diff(g))
    raise ValueError(f"Unknown FRED-MD tcode {code!r} (expected 1-7).")


def _fetch_fred_md_text(url: str) -> str:
    """GET a FRED-MD/QD CSV (Akamai-safe via curl_cffi impersonation);
    raise on failure."""
    response = requests.get(url, impersonate="chrome110", timeout=60)
    response.raise_for_status()
    return response.text


def _fetch_fred_md_bytes(url: str) -> bytes:
    """GET a FRED-MD vintage archive (zip) as bytes."""
    response = requests.get(url, impersonate="chrome110", timeout=180)
    response.raise_for_status()
    return response.content


def _looks_like_fred_md(text: str | None) -> bool:
    """True if ``text`` is a FRED-MD/QD CSV (first cell ``sasdate``) —
    guards 200-OK HTML pages."""
    if text is None or not text.strip():
        return False
    lines = [ln for ln in text.lstrip("﻿").splitlines() if ln.strip()]
    return lines[0].split(",")[0].strip().lower() == "sasdate"


def _vintage_label(name: str) -> str | None:
    """Extract a ``YYYY-MM`` vintage label from an archived filename,
    or None."""
    m = _VINTAGE_DASH.search(name) or _VINTAGE_M.search(name)
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}" if m else None


def _fred_md_wide(text: str, transform: bool) -> pl.DataFrame:
    """Parse one FRED-MD/QD vintage CSV into a wide frame
    ``[date, <series...>]``.

    Row 1 is the header (``sasdate`` + series), row 2 the
    ``Transform:`` row of tcodes, and the body the levels. With
    ``transform=True`` each series' McCracken-Ng stationarity transform
    (tcode) is applied per vintage (causal, so point-in-time safe);
    ``transform=False`` keeps raw levels.
    """
    raw = pl.read_csv(text.encode("utf-8"), infer_schema_length=0)
    date_col = raw.columns[0]
    # Some archived vintages end the header with a trailing comma, which
    # yields an unnamed empty column that is not a series.
    series_cols = [c for c in raw.columns[1:] if c.strip()]
    tcodes = {c: int(round(float(raw[0, c]))) for c in series_cols}

    body = raw.slice(1)
    body = body.with_columns(
        pl.col(date_col)
        .str.strip_chars()
        .str.to_date("%m/%d/%Y", strict=False)
        .alias("__fred_md_date")
    ).filter(pl.col("__fred_md_date").is_not_null())
    levels = body.select(
        pl.col("__fred_md_date").alias("date"),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in series_cols],
    )
    if transform:
        levels = levels.with_columns(
            [
                pl.Series(
                    c,
                    _apply_fred_md_tcode(
                        levels.get_column(c).to_numpy(), tcodes[c]
                    ),
                )
                for c in series_cols
            ]
        ).with_columns([pl.col(c).fill_nan(None) for c in series_cols])
    return levels


def _read_archive(
    url: str, transform: bool, want: str | None = None
) -> dict[str, pl.DataFrame]:
    """Download a vintage archive (zip) and parse its CSVs →
    ``{vintage_label: wide_frame}``.

    ``want`` returns just that one vintage (stops early); otherwise
    every vintage in the zip.
    """
    out: dict[str, pl.DataFrame] = {}
    with zipfile.ZipFile(io.BytesIO(_fetch_fred_md_bytes(url))) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".csv"):
                continue
            label = _vintage_label(name.rsplit("/", 1)[-1])
            if (
                label is None
                or label in out
                or (want is not None and label != want)
            ):
                continue
            text = zf.read(name).decode("latin-1")
            if _looks_like_fred_md(text):
                out[label] = _fred_md_wide(text, transform)
                if want is not None:
                    break
    return out


def download_data_fred_md(
    database: str = "FRED-MD",
    transform: bool = False,
    vintage: str = "latest",
) -> pl.DataFrame:
    """
    Download and process a FRED-MD / FRED-QD database (McCracken-Ng).

    Fetches a vintage of the FRED-MD (monthly) or FRED-QD (quarterly)
    macroeconomic database - a curated, balanced panel of macro series - as a
    wide table (one column per series, matching the other factor/predictor
    datasets). Each series has a McCracken-Ng stationarity transform code
    (tcode); ``transform=True`` applies it per series. FRED-MD/QD publish a new
    vintage every month, so a specific release can be requested by its
    ``YYYY-MM`` label - or the entire real-time panel with ``vintage='all'`` -
    for point-in-time analysis.

    Parameters
    ----------
    database : str
        Which database to download: ``'FRED-MD'`` (monthly) or ``'FRED-QD'``
        (quarterly). The frequency is implied by the database.
    transform : bool, default False
        If ``True``, apply each series' McCracken-Ng stationarity transform
        (tcode 1-7). If ``False``, return raw levels.
    vintage : str, default 'latest'
        Which release(s) to download: ``'latest'`` (the current vintage), a
        ``'YYYY-MM'`` label for one historical release (e.g. ``'2020-03'``;
        recent ones are hosted individually, older ones are extracted from the
        St. Louis Fed vintage archives), or ``'all'`` for every archived
        vintage stacked (the full real-time panel; FRED-MD reaches back to
        1999-08, FRED-QD to 2018-05).

    Returns
    -------
    pl.DataFrame
        A wide data frame ``['date', <series...>]``. For a specific ``vintage``
        or ``'all'`` a ``'vintage'`` column (the ``YYYY-MM`` release label) is
        inserted after ``date``.

    References
    ----------
    McCracken, M. W., and Ng, S. (2016). FRED-MD: A Monthly Database for
    Macroeconomic Research. Journal of Business & Economic Statistics, 34(4),
    574-589. https://doi.org/10.1080/07350015.2015.1086655

    McCracken, M. W., and Ng, S. (2021). FRED-QD: A Quarterly Database for
    Macroeconomic Research. Federal Reserve Bank of St. Louis Review, 103(1),
    1-44. https://doi.org/10.20955/r.103.1-44

    Examples
    --------
    ```python
    from tidyfinance import download_data
    download_data("FRED", "FRED-MD")
    download_data("FRED", "FRED-MD", transform=True)
    download_data("FRED", "FRED-MD", vintage="2020-03")
    download_data("FRED", "FRED-MD", vintage="all")
    download_data("FRED", "FRED-QD")
    ```
    """
    if database not in _FRED_MD_SPEC:
        raise ValueError(
            f"Unsupported database: {database!r}. Use 'FRED-MD' or 'FRED-QD'."
        )
    sub = _FRED_MD_SPEC[database]["sub"]

    if vintage == "latest":
        text = _fetch_fred_md_text(f"{_FRED_MD_BASE}/{sub}/current.csv")
        if not _looks_like_fred_md(text):
            raise ValueError(
                "The FRED-MD/QD 'current' file was not a valid CSV; "
                "try again later."
            )
        return _fred_md_wide(text, transform)

    if vintage == "all":
        return _download_fred_md_all(database, transform)

    if not re.fullmatch(r"\d{4}-\d{2}", vintage):
        raise ValueError(
            f"vintage must be 'latest', 'all', or a 'YYYY-MM' label; "
            f"got {vintage!r}."
        )

    frame = _download_fred_md_vintage(database, vintage, transform)
    frame = frame.insert_column(
        1, pl.Series("vintage", [vintage] * frame.height)
    )
    return frame


def _fred_md_individual_names(label: str, suffix: str) -> tuple[str, ...]:
    """Candidate individually-hosted filenames for a vintage: e.g.
    '2025-04-md.csv', 'fred-md_2025m04.csv', '2025-04.csv'."""
    year, month = label.split("-")
    return (
        f"{label}-{suffix}.csv",
        f"fred-{suffix}_{year}m{month}.csv",
        f"{label}.csv",
    )


def _download_fred_md_vintage(
    database: str, vintage: str, transform: bool
) -> pl.DataFrame:
    """One historical release: from the covering archive if any, else
    the individually-hosted file."""
    spec = _FRED_MD_SPEC[database]
    for lo, hi, url in spec["archives"]:
        if lo <= vintage <= hi:
            found = _read_archive(url, transform, want=vintage)
            if vintage in found:
                return found[vintage]
            raise ValueError(
                f"vintage {vintage!r} not found in its FRED-MD/QD archive."
            )

    sub = spec["sub"]
    for name in _fred_md_individual_names(vintage, spec["suffix"]):
        try:
            text = _fetch_fred_md_text(f"{_FRED_MD_BASE}/{sub}/{name}")
        except Exception:
            continue
        # reject 200-OK HTML placeholders for unpublished months
        if _looks_like_fred_md(text):
            return _fred_md_wide(text, transform)
    raise ValueError(
        f"Could not fetch FRED-MD/QD vintage {vintage!r} (not in an "
        "archive and not individually hosted - it may be unpublished)."
    )


def _download_fred_md_all(database: str, transform: bool) -> pl.DataFrame:
    """Every archived vintage + the individually-hosted recent ones →
    wide real-time panel."""
    spec = _FRED_MD_SPEC[database]
    frames: dict[str, pl.DataFrame] = {}
    last_archived = None
    for _lo, hi, url in spec["archives"]:
        frames.update(_read_archive(url, transform))
        last_archived = hi if last_archived is None else max(last_archived, hi)

    sub, suffix = spec["sub"], spec["suffix"]
    year, month = (
        int(part) for part in (last_archived or "2015-01").split("-")
    )
    today = dt.date.today()
    while (year, month) <= (today.year, today.month):
        label = f"{year:04d}-{month:02d}"
        month += 1
        if month > 12:
            year, month = year + 1, 1
        if label in frames:
            continue
        for name in _fred_md_individual_names(label, suffix):
            try:
                text = _fetch_fred_md_text(f"{_FRED_MD_BASE}/{sub}/{name}")
            except Exception:
                continue
            if _looks_like_fred_md(text):
                frames[label] = _fred_md_wide(text, transform)
                break

    if not frames:
        raise ValueError("No FRED-MD/QD vintages could be downloaded.")
    parts = []
    for label, frame in frames.items():
        parts.append(
            frame.insert_column(
                1, pl.Series("vintage", [label] * frame.height)
            )
        )
    out = pl.concat(parts, how="diagonal")
    return out.sort(["vintage", "date"])


def download_data_stock_prices(
    symbols: str | list,
    start_date: str = None,
    end_date: str = None,
) -> pl.DataFrame:
    """
    Download stock data from Yahoo Finance.

    Downloads historical stock data from Yahoo Finance for the given
    symbols and date range. Dates are trading days in the exchange's
    local time zone reported by Yahoo Finance (UTC when missing). Both
    start_date and end_date are inclusive.

    Parameters
    ----------
    symbols : str or list of str
        A character vector of stock symbols to download data for. At
        least one symbol must be provided.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, a one-year subset
        of the dataset is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, a one-year subset
        of the dataset is returned.

    Returns
    -------
    pl.DataFrame
        A data frame containing the downloaded stock data with columns
        'symbol', 'date', 'volume', 'open', 'low', 'high', 'close', and
        'adjusted_close'.

    Examples
    --------
    ```python
    from tidyfinance import download_data_stock_prices
    download_data_stock_prices(['AAPL', 'MSFT'])
    download_data_stock_prices('GOOGL', '2021-01-01', '2022-01-01')
    ```
    """
    if isinstance(symbols, str):
        symbols = [symbols]
    elif not isinstance(symbols, list) or not all(
        isinstance(sym, str) for sym in symbols
    ):
        raise ValueError("symbols must be a list of stock symbols (strings).")

    start_date, end_date = _validate_dates(
        start_date, end_date, use_default_range=True
    )

    # Buffer the UTC request window to include boundary trading days in
    # every exchange time zone, then filter on local dates below.
    request_buffer = dt.timedelta(days=2)
    start_timestamp = calendar.timegm(
        (start_date - request_buffer).timetuple()
    )
    end_timestamp = calendar.timegm((end_date + request_buffer).timetuple())

    all_data = []

    for symbol in symbols:
        url = (
            f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
            f"?period1={start_timestamp}&period2={end_timestamp}"
            "&interval=1d"
        )

        response = requests.get(url, impersonate="chrome120")

        if response.status_code == 200:
            raw_data = response.json().get("chart", {}).get("result", [])

            if (not raw_data) or ("timestamp" not in raw_data[0]):
                warnings.warn(
                    f"No data found for {symbol}.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            timestamps = raw_data[0]["timestamp"]
            indicators = raw_data[0]["indicators"]["quote"][0]
            adjusted_close = raw_data[0]["indicators"]["adjclose"][0][
                "adjclose"
            ]

            # Daily timestamps mark the exchange-local market open,
            # which can fall on the preceding calendar day in UTC.
            meta = raw_data[0].get("meta") or {}
            exchange_timezone = meta.get("exchangeTimezoneName") or "UTC"
            dates = (
                pl.from_epoch(
                    pl.Series(timestamps, dtype=pl.Int64), time_unit="s"
                )
                .dt.replace_time_zone("UTC")
                .dt.convert_time_zone(exchange_timezone)
                .dt.date()
            )
            df_symbol = pl.DataFrame(
                {
                    "symbol": [symbol] * len(dates),
                    "date": dates,
                    "volume": indicators.get("volume"),
                    "open": indicators.get("open"),
                    "low": indicators.get("low"),
                    "high": indicators.get("high"),
                    "close": indicators.get("close"),
                    "adjusted_close": adjusted_close,
                }
            )

            all_data.append(
                df_symbol.filter(
                    pl.col("date").is_between(start_date, end_date)
                )
            )

        else:
            warnings.warn(
                f"Failed to retrieve data for symbol {symbol} "
                f"(Status code: {response.status_code})",
                UserWarning,
                stacklevel=2,
            )
    if all_data:
        df_all = pl.concat(all_data, how="vertical_relaxed")
    else:
        df_all = pl.DataFrame()
    return df_all


_OSAP_DATASETS = (
    "long_short_returns",
    "signal_doc",
    "predictors",
    "signed_predictors",
)
_OSAP_LATEST_RELEASE = "2026.10"
_OSAP_RELEASES = (
    _OSAP_LATEST_RELEASE,
    "2025.10",
    "2024.10",
    "2024.08",
    "2023.08",
    "2022.04",
    "2022.03",
    "2021.04",
    "2021.03",
)
_OSAP_HF_URL = (
    "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/"
)
_OSAP_MAX_TRIES = 3


class _OsapFileNotFound(Exception):
    """Hugging Face has no file at the URL (HTTP 404)."""


def _osap_release_urls(release, dataset: str = "long_short_returns") -> list:
    """Build the Hugging Face URLs of an OSAP file.

    Each OSAP data release is a branch of the Hugging Face dataset. The
    latest release is on a branch named 'Data-Release-<release>', the
    older ones on a branch named like the release. The latest release
    can therefore move to a branch named like the release once OSAP
    publishes the next one, so it also gets a URL on that branch.

    Parameters
    ----------
    release : str or None
        The OSAP data release, e.g. '2026.10', or None for the latest.
    dataset : str
        The dataset, see 'download_data_osap'.

    Returns
    -------
    list of str
        The URLs of the parquet file, in the order to try them.
    """
    if release is None:
        release = _OSAP_LATEST_RELEASE
    releases = list(_OSAP_RELEASES)
    # The signal documentation is a parquet file from release 2022.03 on.
    if dataset == "signal_doc":
        releases = [r for r in releases if r not in ("2021.04", "2021.03")]
    if not isinstance(release, str) or release not in releases:
        raise ValueError(
            f"'release' must be one of {', '.join(map(repr, releases))} "
            f"for '{dataset}'. You supplied {release!r}."
        )

    ls_folder = (
        "Full_Sets_Main" if release == "2021.03" else "Full%20Sets%20OP"
    )
    path = {
        "long_short_returns": (
            f"Portfolios/{ls_folder}/PredictorLSretWide.parquet"
        ),
        "signal_doc": "SignalDoc.parquet",
        "predictors": "Firm%20Level%20Characteristics/Predictors.parquet",
        "signed_predictors": (
            "Firm%20Level%20Characteristics/signed_predictors_dl_wide.parquet"
        ),
    }[dataset]

    if release == _OSAP_LATEST_RELEASE:
        branches = [f"Data-Release-{release}", release]
    else:
        branches = [release]
    return [f"{_OSAP_HF_URL}{branch}/{path}" for branch in branches]


def _download_osap_file(url: str, path: str) -> None:
    """Download a file from Hugging Face to 'path'.

    The file is streamed to disk, since the firm-level predictors are
    about 2 GB. When Hugging Face refuses the file because of its rate
    limit (HTTP 429), the download waits until the limit resets and
    tries again, twice at most.

    Raises
    ------
    _OsapFileNotFound
        If Hugging Face has no file at 'url'.
    RuntimeError
        If the rate limit still refuses the file after three attempts.
    """
    headers = {}
    token = os.getenv("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(1, _OSAP_MAX_TRIES + 1):
        response = requests.get(
            url,
            headers=headers,
            impersonate="chrome",
            timeout=(30, 300),
            stream=True,
        )
        try:
            if response.status_code == 404:
                raise _OsapFileNotFound(url)
            if response.status_code == 429:
                seconds = _rate_limit_reset(response)
                if attempt == _OSAP_MAX_TRIES:
                    raise RuntimeError(
                        "Hugging Face refused the download because of its "
                        "rate limit. The limit resets in "
                        f"{seconds} second{'s' if seconds != 1 else ''}. "
                        "Try again then."
                    )
                _wait_for_rate_limit(seconds)
                continue
            response.raise_for_status()
            with open(path, "wb") as f:
                for chunk in response.iter_content():
                    f.write(chunk)
            return
        finally:
            response.close()


def _read_osap_parquet(urls: list, signals, id_columns: list):
    """Read an OSAP parquet file from Hugging Face.

    Parameters
    ----------
    urls : list of str
        The URLs of the file, in the order to try them when a URL is not
        found.
    signals : list of str or None
        The signals to read; None reads all columns.
    id_columns : list of str
        The columns to read besides 'signals'.

    Returns
    -------
    tuple
        The data frame and the names in 'signals' that the file does not
        have, in which case the data frame is empty.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "osap.parquet")
        try:
            _download_osap_file(urls[0], path)
        except _OsapFileNotFound:
            if len(urls) == 1:
                raise
            _download_osap_file(urls[1], path)

        columns = list(pl.read_parquet_schema(path))
        if signals is None:
            select = None
        else:
            unknown = [s for s in signals if s not in columns]
            if unknown:
                return pl.DataFrame(), unknown
            select = id_columns + list(signals)
        # Without memory mapping, the file can be deleted right after
        # reading, also on Windows.
        data = pl.read_parquet(
            path, columns=select, use_pyarrow=True, memory_map=False
        )
    return data, []


def _read_osap_google_drive(sheet_id: str, signals, id_columns: list):
    """Read OSAP long-short returns from Google Drive.

    Returns the data frame and the names in 'signals' that the file does
    not have, in which case the data frame is empty.
    """
    url = f"https://drive.google.com/uc?export=download&id={sheet_id}"
    data = _fetch_google_drive_csv(url)
    if signals is None:
        return data, []
    unknown = [s for s in signals if s not in data.columns]
    if unknown:
        return pl.DataFrame(), unknown
    return data.select(id_columns + list(signals)), []


def download_data_osap(
    start_date: str = None,
    end_date: str = None,
    sheet_id: str = None,
    dataset: str = "long_short_returns",
    release: str = None,
    signals=None,
) -> pl.DataFrame:
    """
    Download and process Open Source Asset Pricing data.

    Downloads data from Open Source Asset Pricing (OSAP,
    https://www.openassetpricing.com/data/): the monthly long-short
    returns of the predictor portfolios, the signal documentation, or
    the monthly firm-level predictors (signals). The column names are
    converted to snake_case, dates are aligned to the beginning of the
    month, and the data are optionally filtered by a date range.

    The data come from the OSAP dataset on Hugging Face
    (https://huggingface.co/datasets/OpenSourceAP/CrossSection), which
    keeps every data release on its own branch. 'release' selects the
    release. Releases up to October 2025 were also distributed on
    Google Drive. Pass the Google Drive file ID of a wide CSV of
    long-short returns to 'sheet_id' to download it from Google Drive
    instead.

    The datasets are:

    - 'long_short_returns': monthly long-short returns of the
      predictor portfolios, constructed as in the original papers, with
      one column per predictor. The returns are in percent in the
      source file, so they are divided by 100 to obtain plain numeric
      (decimal) returns.
    - 'signal_doc': the documentation of all predictors and placebos,
      one row per signal, e.g., its category, original paper, and sign.
      The 'acronym' column holds the OSAP names of the signals, which
      'signals' takes. Available from release '2022.03'.
    - 'predictors': the monthly firm-level predictors, with columns
      'permno', 'date', and one column per predictor. The values are
      not scaled. 'Price', 'Size', and 'STreversal' are not included
      because they require a WRDS subscription.
    - 'signed_predictors': the same as 'predictors', but each predictor
      is multiplied by its sign in 'signal_doc' so that a higher value
      implies a higher expected return.

    The files of 'predictors' and 'signed_predictors' are about 2 GB.
    The whole file is downloaded in either case, but 'signals' reads
    only the selected predictors into memory.

    The dates of the predictors and the long-short returns differ by
    one month. A predictor dated the first of a month is observed at
    the end of that month and predicts the returns after it, while a
    long-short return is dated the first of the month in which it is
    earned. To relate the two, join the predictors of month t to the
    returns of month t + 1, not on 'date'.

    Google Drive limits how often a shared file can be downloaded. When
    the limit is reached, Google Drive returns an error page instead of
    the data and the function returns an empty data frame with a
    warning that says why. The limit is usually lifted within 24 hours.

    Parameters
    ----------
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned. Ignored for 'signal_doc'.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned. Ignored for 'signal_doc'.
    sheet_id : str, optional
        The Google Drive file ID of a wide CSV of monthly long-short
        returns, e.g., '10sOryk_ddjkXagaajTKUk1nwJs2ZLRiI' for the
        October 2025 release (v2.0.0). If provided, the data are
        downloaded from Google Drive instead of Hugging Face, and
        'release' must not be set. Only for 'long_short_returns'.
    dataset : str, default 'long_short_returns'
        The dataset to download: 'long_short_returns',
        'signal_doc', 'predictors', or 'signed_predictors'.
    release : str, optional
        The OSAP data release to download from Hugging Face. The
        default, None, is the October 2026 release ('2026.10',
        v2.1.0). The other supported releases are '2025.10', '2024.10',
        '2024.08', '2023.08', '2022.04', '2022.03', '2021.04', and
        '2021.03'. The releases of 2020 have no wide file of long-short
        returns or firm-level predictors.
    signals : str or list of str, optional
        Predictors to read for 'long_short_returns', 'predictors', and
        'signed_predictors', using the OSAP names in the 'acronym'
        column of 'signal_doc', e.g., 'BM' for the time series of a
        single factor or ['BM', 'Mom12m']. If not provided, all
        predictors are returned.

    Returns
    -------
    pl.DataFrame
        A data frame containing the processed data. The column names
        are converted to snake_case, the 'date' column is aligned to
        the beginning of the month, and the data is filtered by the
        specified date range if 'start_date' and 'end_date' are
        provided. See above for how the dates of the predictors relate
        to the dates of the long-short returns.

    Raises
    ------
    ValueError
        If 'dataset', 'release', or 'signals' is not supported, if
        'sheet_id' is combined with 'release' or another dataset than
        'long_short_returns', or if 'signals' contains names that the
        file does not have.

    Examples
    --------
    ```python
    from tidyfinance import download_data_osap
    osap = download_data_osap(
        start_date='2020-01-01', end_date='2020-06-30'
    )
    # An earlier release
    osap_2025 = download_data_osap(release='2025.10')
    # The time series of a single factor
    osap_bm = download_data_osap(signals='BM')
    # Signal documentation
    signal_doc = download_data_osap(dataset='signal_doc')
    # Firm-level predictors (downloads about 2 GB)
    predictors = download_data_osap(
        start_date='2020-01-01',
        end_date='2020-12-31',
        dataset='signed_predictors',
        signals=['BM', 'Mom12m'],
    )
    ```
    """
    if not isinstance(dataset, str) or dataset not in _OSAP_DATASETS:
        raise ValueError(
            "'dataset' must be one of "
            f"{', '.join(map(repr, _OSAP_DATASETS))}. "
            f"You supplied {dataset!r}."
        )
    if sheet_id is not None and dataset != "long_short_returns":
        raise ValueError(
            "'sheet_id' is only supported for 'long_short_returns'."
        )
    if sheet_id is not None and release is not None:
        raise ValueError("Supply either 'release' or 'sheet_id', not both.")
    if signals is not None and dataset == "signal_doc":
        raise ValueError("'signals' is not supported for 'signal_doc'.")
    if isinstance(signals, str):
        signals = [signals]
    if signals is not None and (
        not isinstance(signals, (list, tuple))
        or len(signals) == 0
        or not all(isinstance(s, str) for s in signals)
    ):
        raise ValueError(
            "'signals' must be a non-empty string or list of strings."
        )

    id_columns = {
        "long_short_returns": ["date"],
        "signal_doc": [],
    }.get(dataset, ["permno", "yyyymm"])

    if sheet_id is not None:

        def download():
            return _read_osap_google_drive(sheet_id, signals, id_columns)

    else:
        urls = _osap_release_urls(release, dataset)

        def download():
            return _read_osap_parquet(urls, signals, id_columns)

    if dataset != "signal_doc":
        start_date, end_date = _validate_dates(start_date, end_date)
    if dataset in ("predictors", "signed_predictors"):
        _inform(
            f"Downloading '{dataset}' (about 2 GB). This can take a while."
        )

    try:
        raw_data, unknown = download()
    except Exception as e:
        warnings.warn(
            "Failed to download or process the resource. The resource may "
            "not be available, or the URL may have changed. "
            f"Error message: {e}",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )
        raw_data, unknown = pl.DataFrame(), []

    # Raised here, so that an unknown signal is not reported as a failed
    # download.
    if unknown:
        raise ValueError(
            f"'signals' contains unknown names: {unknown}. Use the OSAP "
            "names in the 'acronym' column of 'signal_doc', e.g., 'BM' "
            "instead of 'bm'."
        )

    if raw_data.is_empty():
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )
        return raw_data

    if dataset == "signal_doc":
        return raw_data.rename(
            {col: _transfrom_to_snake_case(col) for col in raw_data.columns}
        )

    if dataset == "long_short_returns":
        if raw_data.schema["date"] == pl.String:
            date = pl.col("date").str.to_date(strict=False)
        else:
            date = pl.col("date").cast(pl.Date)
        processed_data = raw_data.with_columns(
            date.dt.truncate("1mo").alias("date")
        ).rename(
            {col: _transfrom_to_snake_case(col) for col in raw_data.columns}
        )
        # All columns except the date are long-short returns in percent,
        # so scale them to plain numeric (decimal) returns.
        processed_data = processed_data.with_columns(
            [pl.col(c) / 100 for c in processed_data.columns if c != "date"]
        )
    else:
        # Signals at the end of month yyyymm predict the returns after it.
        yyyymm = pl.col("yyyymm").cast(pl.Int64)
        processed_data = raw_data.with_columns(
            pl.date(yyyymm // 100, yyyymm % 100, 1).alias("date")
        )
        other = [
            c
            for c in processed_data.columns
            if c not in ("permno", "date", "yyyymm")
        ]
        processed_data = processed_data.select(
            ["permno", "date"] + other
        ).rename(
            {
                col: _transfrom_to_snake_case(col)
                for col in processed_data.columns
                if col != "yyyymm"
            }
        )

    if start_date and end_date:
        processed_data = processed_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

    return processed_data


def download_data_pastor_stambaugh(
    start_date: str = None,
    end_date: str = None,
    url: str = (
        "https://faculty.wharton.upenn.edu/wp-content/uploads/2016/11/"
        "liq_data_1962_2025.txt"
    ),
) -> pl.DataFrame:
    """
    Download and process Pastor-Stambaugh liquidity factors.

    Downloads and processes the liquidity factor data of Pastor and
    Stambaugh (2003) from
    `Stambaugh's data library
    <https://fnce.wharton.upenn.edu/profile/stambaug/#misc>`_. The source
    is a whitespace-delimited text file whose header lines start with
    a percent sign. The function reads the three liquidity series,
    aligns the monthly date to the beginning of the month, and
    optionally filters the data based on a provided date range.

    The series are already expressed as plain numeric (decimal) values
    in the source data, so no rescaling is applied. The traded
    liquidity factor is only available from 1968 onward; earlier
    observations are coded as -99 in the source file and are returned
    as missing values.

    Parameters
    ----------
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full
        dataset is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    url : str, optional
        The URL of the liquidity data file. Because the file name
        embeds the last year of data, the default points to the most
        recent file known at release time; override it when a newer
        file becomes available.

    Returns
    -------
    pl.DataFrame
        A data frame with the columns 'date' (aligned to the
        beginning of the month), 'agg_liq' (levels of aggregate
        liquidity), 'innov_liq' (innovations in aggregate liquidity,
        the non-traded liquidity factor), and 'traded_liq' (the traded
        liquidity factor LIQ_V), filtered by the specified date range
        if 'start_date' and 'end_date' are provided.

    References
    ----------
    Pastor, L., and Stambaugh, R. F. (2003). Liquidity risk and
    expected stock returns. Journal of Political Economy, 111(3),
    642-685. https://doi.org/10.1086/374184

    Examples
    --------
    ```python
    from tidyfinance import download_data_pastor_stambaugh
    pastor_stambaugh = download_data_pastor_stambaugh(
        start_date='2020-01-01', end_date='2020-12-31'
    )
    ```
    """
    start_date, end_date = _validate_dates(start_date, end_date)

    try:
        raw_data = _fetch_whitespace_table(
            url,
            names=["month", "agg_liq", "innov_liq", "traded_liq"],
        )
    except Exception:
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()

    if raw_data.is_empty():
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return raw_data

    # The traded factor is coded -99 before it becomes available (1968).
    liquidity_columns = ["agg_liq", "innov_liq", "traded_liq"]
    processed_data = raw_data.with_columns(
        (pl.col("month").cast(pl.String) + "01")
        .str.to_date("%Y%m%d")
        .alias("date")
    )
    processed_data = processed_data.with_columns(
        [
            pl.when(pl.col(c) == -99)
            .then(None)
            .otherwise(pl.col(c))
            .alias(c)
            for c in liquidity_columns
        ]
    )
    processed_data = processed_data.select(["date", *liquidity_columns])

    if start_date and end_date:
        processed_data = processed_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

    return processed_data


def download_data_stambaugh_yuan(
    dataset: str = "monthly",
    start_date: str = None,
    end_date: str = None,
    url: str = (
        "https://faculty.wharton.upenn.edu/wp-content/uploads/2016/11/"
    ),
) -> pl.DataFrame:
    """
    Download and process Stambaugh-Yuan mispricing factors.

    Downloads and processes the mispricing factor data of Stambaugh
    and Yuan (2017) from
    `Stambaugh's data library
    <https://fnce.wharton.upenn.edu/profile/stambaug/#misc>`_. The
    four-factor model (M4) combines the market and size factors with two
    mispricing factors, 'mgmt' (management) and 'perf' (performance).
    The function downloads the requested frequency, aligns the date,
    renames the columns to the package conventions, and optionally
    filters the data based on a provided date range.

    Returns are already expressed as plain numeric (decimal) values in
    the source data, so no rescaling is applied. The source files
    currently end in December 2016; a requested date range that lies
    entirely outside the available data emits a warning and returns
    an empty data frame.

    Parameters
    ----------
    dataset : str, default 'monthly'
        The data frequency to download, either 'monthly' or 'daily'.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full
        dataset is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    url : str, optional
        The base URL from which to download the dataset files. The
        file name ('M4.csv' or 'M4d.csv') is appended based on
        'dataset'.

    Returns
    -------
    pl.DataFrame
        A data frame with the columns 'date' (aligned to the
        beginning of the month for monthly data), 'mkt_excess' (the
        market excess return), 'smb' (size), 'mgmt' (the management
        mispricing factor), 'perf' (the performance mispricing
        factor), and 'risk_free' (the risk-free rate). All returns are
        plain numeric (decimal) values, filtered by the specified
        date range if 'start_date' and 'end_date' are provided.

    References
    ----------
    Stambaugh, R. F., and Yuan, Y. (2017). Mispricing factors. Review
    of Financial Studies, 30(4), 1270-1315.
    https://doi.org/10.1093/rfs/hhw107

    Examples
    --------
    ```python
    from tidyfinance import download_data_stambaugh_yuan
    download_data_stambaugh_yuan(
        start_date='2015-01-01', end_date='2016-12-31'
    )
    download_data_stambaugh_yuan(
        dataset='daily', start_date='2016-01-01', end_date='2016-12-31'
    )
    ```
    """
    if dataset not in ("monthly", "daily"):
        raise ValueError("'dataset' must be 'monthly' or 'daily'.")

    start_date, end_date = _validate_dates(start_date, end_date)

    file = "M4d.csv" if dataset == "daily" else "M4.csv"

    try:
        raw_data = _fetch_csv(f"{url}{file}")
    except Exception:
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()

    if raw_data.is_empty():
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return raw_data

    # The monthly file keys rows by YYYYMM, the daily file by YYYYMMDD.
    if dataset == "daily":
        processed_data = raw_data.with_columns(
            pl.col("DATE")
            .cast(pl.String)
            .str.to_date("%Y%m%d")
            .alias("date")
        )
    else:
        processed_data = raw_data.with_columns(
            (pl.col("YYYYMM").cast(pl.String) + "01")
            .str.to_date("%Y%m%d")
            .alias("date")
        )

    processed_data = processed_data.rename(
        {
            "MKTRF": "mkt_excess",
            "SMB": "smb",
            "MGMT": "mgmt",
            "PERF": "perf",
            "RF": "risk_free",
        },
        strict=False,
    ).select(["date", "mkt_excess", "smb", "mgmt", "perf", "risk_free"])

    if start_date and end_date:
        filtered_data = processed_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

        if filtered_data.is_empty():
            available_start = processed_data.get_column("date").min()
            available_end = processed_data.get_column("date").max()
            warnings.warn(
                "The requested date range lies outside the available "
                "Stambaugh-Yuan data. Available data range: "
                f"{available_start} to {available_end}.",
                UserWarning,
                stacklevel=2,
            )

        processed_data = filtered_data

    return processed_data


_JKP_BASE_URL = "https://data.jkpfactors.com"


def _fetch_jkp_availability(max_tries: int = 3) -> dict:
    """
    Fetch the Global Factor Data availability manifest.

    Downloads and parses the JSON availability manifest that lists the
    regions, factors, and frequency restrictions offered by
    `Global Factor Data <https://jkpfactors.com/data>`_.

    Parameters
    ----------
    max_tries : int, default 3
        Number of download attempts before giving up.

    Returns
    -------
    dict
        The parsed manifest, including the 'factors', 'portfolios',
        and 'industry' keys (each mapping region codes to the
        available selectors) and 'factors_monthly_only' (region codes
        mapped to factors available at monthly frequency only).

    Raises
    ------
    Exception
        If the manifest could not be downloaded after 'max_tries'
        attempts.
    """
    url = f"{_JKP_BASE_URL}/public/availability.json"
    last_error = None
    for _ in range(max_tries):
        try:
            response = requests.get(url, timeout=60, impersonate="chrome120")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            last_error = e
    raise last_error


def _validate_jkp_selection(
    availability: dict,
    dataset: str,
    region: str,
    selector: list,
    frequency: str,
) -> None:
    """
    Validate a Global Factor Data selection against the manifest.

    Parameters
    ----------
    availability : dict
        The manifest returned by '_fetch_jkp_availability'.
    dataset : str
        One of 'factors', 'portfolios', or 'industry'.
    region : str
        The region or country code to validate.
    selector : list of str
        The factor codes, themes, or industry classification to
        validate.
    frequency : str
        Either 'monthly' or 'daily'.

    Raises
    ------
    ValueError
        If 'region' is not available for 'dataset', if a value of
        'selector' is not available for 'region', or if a value of
        'selector' is only available at monthly frequency but
        'frequency' is 'daily'. The error names every such value.
    """
    regions = list(availability.get(dataset, {}).keys())
    if region not in regions:
        raise ValueError(
            f"Unsupported region: {region!r} for dataset {dataset!r}. "
            "Use list_supported_jkp_factors(dataset="
            f"{dataset!r}) to see valid regions."
        )

    available = availability[dataset][region]
    unsupported = [s for s in selector if s not in available]
    if unsupported:
        raise ValueError(
            f"Unsupported selection {', '.join(map(repr, unsupported))} "
            f"for region {region!r} in dataset {dataset!r}. Use "
            f"list_supported_jkp_factors({region!r}, {dataset!r}) to see "
            "valid values."
        )

    if dataset == "factors" and frequency == "daily":
        monthly = availability.get("factors_monthly_only", {}).get(region, [])
        monthly_only = [s for s in selector if s in monthly]
        if monthly_only:
            verb = "is" if len(monthly_only) == 1 else "are"
            raise ValueError(
                f"{', '.join(map(repr, monthly_only))} {verb} only available "
                f"at monthly frequency for region {region!r}. Set "
                "frequency='monthly'."
            )


def _build_jkp_url(
    dataset: str, region: str, selector: str, frequency: str, weighting: str
) -> str:
    """
    Build the download URL for a Global Factor Data archive.

    Parameters
    ----------
    dataset : str
        One of 'factors', 'portfolios', or 'industry'.
    region : str
        The region or country code.
    selector : str
        The factor code, theme, or industry classification.
    frequency : str
        Either 'monthly' or 'daily'. Ignored for 'industry', which is
        only published at monthly frequency.
    weighting : str
        The portfolio weighting scheme.

    Returns
    -------
    str
        The URL of the zipped CSV archive.
    """

    def b(x: str) -> str:
        # The S3 object keys wrap each selector in literal square
        # brackets, which are URL-encoded as %5B and %5D.
        return f"%5B{x}%5D"

    if dataset == "factors":
        return (
            f"{_JKP_BASE_URL}/public/"
            f"{b(region)}_{b(selector)}_{b(frequency)}_{b(weighting)}.zip"
        )
    elif dataset == "portfolios":
        return (
            f"{_JKP_BASE_URL}/public/portfolios/"
            f"{b(region)}_{b(selector)}_{b(frequency)}_{b(weighting)}.zip"
        )
    else:
        # The industry dataset is only published at monthly frequency.
        return (
            f"{_JKP_BASE_URL}/public/industry/"
            f"{b(region)}_{b(selector)}_{b('monthly')}_{b(weighting)}.zip"
        )


def _build_jkp_reference_url(dataset: str, frequency: str) -> str:
    """
    Build the download URL for a Global Factor Data reference file.

    Parameters
    ----------
    dataset : str
        Either 'nyse_cutoffs' or 'return_cutoffs'.
    frequency : str
        Either 'monthly' or 'daily'. Selects between the monthly and
        daily 'return_cutoffs' file; ignored for 'nyse_cutoffs'.

    Returns
    -------
    str
        The URL of the plain CSV reference file.
    """
    base_url = f"{_JKP_BASE_URL}/public/other"

    if dataset == "nyse_cutoffs":
        return f"{base_url}/nyse_cutoffs.csv"
    elif frequency == "daily":
        return f"{base_url}/return_cutoffs_daily.csv"
    else:
        return f"{base_url}/return_cutoffs.csv"


def _download_jkp_file(url: str, max_tries: int = 5) -> pl.DataFrame:
    """
    Download and read a zipped Global Factor Data CSV file.

    Parameters
    ----------
    url : str
        URL of the zipped CSV archive.
    max_tries : int, default 5
        Number of download attempts before giving up.

    Returns
    -------
    pl.DataFrame
        The first CSV file found in the archive.

    Raises
    ------
    Exception
        If the archive could not be downloaded after 'max_tries'
        attempts.
    ValueError
        If no CSV file is found in the downloaded archive.
    """
    last_error = None
    response = None
    for _ in range(max_tries):
        try:
            response = requests.get(url, timeout=180, impersonate="chrome120")
            response.raise_for_status()
            break
        except Exception as e:
            last_error = e
            response = None
    if response is None:
        raise last_error

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("No CSV file found in the downloaded archive.")
        return pl.read_csv(zf.read(csv_names[0]), null_values=["na"])


def _download_jkp_csv(url: str, max_tries: int = 5) -> pl.DataFrame:
    """
    Download and read a plain Global Factor Data CSV file.

    Parameters
    ----------
    url : str
        URL of the plain CSV file.
    max_tries : int, default 5
        Number of download attempts before giving up.

    Returns
    -------
    pl.DataFrame
        The parsed CSV file.

    Raises
    ------
    Exception
        If the file could not be downloaded after 'max_tries' attempts.
    """
    last_error = None
    for _ in range(max_tries):
        try:
            response = requests.get(url, timeout=180, impersonate="chrome120")
            response.raise_for_status()
            return pl.read_csv(
                io.BytesIO(response.content), null_values=["na"]
            )
        except Exception as e:
            last_error = e
    raise last_error


def _process_jkp_data(
    data: pl.DataFrame,
    date_col: str,
    frequency: str,
    start_date,
    end_date,
) -> pl.DataFrame:
    """
    Normalize dates and filter a Global Factor Data table.

    Parameters
    ----------
    data : pl.DataFrame
        Raw data with a date-like column named 'date_col'.
    date_col : str
        Name of the date column in 'data'. Renamed to 'date' if it
        differs.
    frequency : str
        Either 'monthly' or 'daily'. Monthly dates are aligned to the
        beginning of the month.
    start_date, end_date : datetime.date or None
        Filter bounds. No filtering is applied if either is None.

    Returns
    -------
    pl.DataFrame
        The processed data, filtered by the specified date range if
        both 'start_date' and 'end_date' are provided.
    """
    if date_col != "date":
        data = data.rename({date_col: "date"})

    if data.schema["date"] == pl.String:
        data = data.with_columns(pl.col("date").str.to_date(strict=False))
    else:
        data = data.with_columns(pl.col("date").cast(pl.Date))

    if frequency == "monthly":
        data = data.with_columns(pl.col("date").dt.truncate("1mo"))

    if start_date is not None and end_date is not None:
        data = data.filter(pl.col("date").is_between(start_date, end_date))

    return data


def download_data_jkp(
    dataset: str = "factors",
    region: str = "usa",
    factors: str | list[str] = "all_factors",
    classification: str = "gics",
    frequency: str = "monthly",
    weighting: str = "vw_cap",
    start_date: str = None,
    end_date: str = None,
) -> pl.DataFrame:
    """
    Download and process Global Factor Data.

    Downloads and processes data from
    `Global Factor Data <https://jkpfactors.com/data>`_, the public data
    library accompanying Jensen, Kelly, and Pedersen (2023). The data
    are stored as zipped CSV files (and a few plain CSV reference
    files) at ``data.jkpfactors.com``. For the factor, portfolio, and
    industry products the function validates the requested selection
    against the library's live availability manifest, then downloads
    the matching archive, unzips it, aligns monthly dates to the
    beginning of the month, and optionally filters by a date range.

    Returns are already expressed as plain numeric (decimal) values in
    the source data, so no rescaling is applied. The data are licensed
    under CC BY-NC 4.0 (non-commercial use).

    Parameters
    ----------
    dataset : str, default 'factors'
        The Global Factor Data product to download, one of:
        'factors' (characteristic-managed portfolio returns),
        'portfolios' (the underlying low/middle/high portfolios that
        make up each long-short factor), 'industry' (industry
        returns), 'nyse_cutoffs' (NYSE size breakpoints), or
        'return_cutoffs' (return winsorization cutoffs).
    region : str, default 'usa'
        The region or country to download, using the codes from the
        availability manifest (e.g., 'usa', 'world', 'developed',
        'emerging', or an ISO-3 country code such as 'jpn'). Ignored
        for the reference datasets 'nyse_cutoffs' and
        'return_cutoffs'. Call 'list_supported_jkp_factors' to see the
        available regions.
    factors : str or list of str, default 'all_factors'
        The factor content for the 'factors' and 'portfolios'
        datasets. For 'factors': 'mkt' (the market factor),
        'all_factors' (all factors), 'all_themes' (all themes), a
        theme (e.g., 'value', 'momentum'), or a factor code (e.g.,
        'be_me', 'ret_12_1'). For 'portfolios': a factor code. Several
        values download one file each and combine them into one
        table, e.g. ['be_me', 'ret_12_1']. If any of the files fails
        to download, the function returns an empty data frame instead
        of a partial table. Call
        'list_supported_jkp_factors(region, dataset)' to see the
        values available for a region.
    classification : str, default 'gics'
        The industry classification for the 'industry' dataset,
        either 'gics' or 'ff49' (Fama-French 49 industries).
    frequency : str, default 'monthly'
        The data frequency, either 'monthly' or 'daily'. The
        'industry' dataset is only available at monthly frequency.
        For 'return_cutoffs', the frequency selects the monthly or
        daily cutoff file.
    weighting : str, default 'vw_cap'
        The portfolio weighting scheme: 'vw_cap' (capped
        value-weighted), 'vw' (value-weighted), or 'ew'
        (equal-weighted). Ignored for the reference datasets.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full
        dataset is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.

    Returns
    -------
    pl.DataFrame
        A data frame with the processed data. The 'date' column is
        aligned to the beginning of the month for monthly data, and
        all returns are plain numeric (decimal) values. The remaining
        columns depend on 'dataset': the 'factors' data carry
        'location', 'name', 'freq', 'weighting', 'direction',
        'n_stocks', 'n_stocks_min', and 'ret'; the 'portfolios' data
        add a 'pf' portfolio identifier; the 'industry' data carry the
        classification code alongside 'ret'; and the reference
        datasets carry breakpoint or cutoff columns.

    References
    ----------
    Jensen, T. I., Kelly, B. T., and Pedersen, L. H. (2023). Is there a
    replication crisis in finance? Journal of Finance, 78(5),
    2465-2518. https://doi.org/10.1111/jofi.13249

    Examples
    --------
    ```python
    from tidyfinance import download_data_jkp
    download_data_jkp(
        region='usa', factors='mkt',
        start_date='2000-01-01', end_date='2020-12-31',
    )
    download_data_jkp(
        dataset='portfolios', region='usa', factors='be_me',
        start_date='2000-01-01', end_date='2020-12-31',
    )
    download_data_jkp(region='usa', factors=['be_me', 'ret_12_1'])
    download_data_jkp(dataset='industry', region='usa', classification='gics')
    download_data_jkp(dataset='nyse_cutoffs')
    ```
    """
    supported_datasets = (
        "factors",
        "portfolios",
        "industry",
        "nyse_cutoffs",
        "return_cutoffs",
    )
    if dataset not in supported_datasets:
        raise ValueError(
            f"Unsupported dataset: {dataset!r}. "
            f"Supported datasets: {', '.join(supported_datasets)}."
        )

    if frequency not in ("monthly", "daily"):
        raise ValueError("'frequency' must be 'monthly' or 'daily'.")

    start_date, end_date = _validate_dates(start_date, end_date)

    # Reference datasets are plain CSV files that need neither manifest
    # validation, weighting, nor a region selection.
    if dataset in ("nyse_cutoffs", "return_cutoffs"):
        url = _build_jkp_reference_url(dataset, frequency)
        try:
            raw_data = _download_jkp_csv(url)
        except Exception:
            raw_data = pl.DataFrame()

        if raw_data.is_empty():
            warnings.warn(
                "Returning an empty dataset due to a download or "
                "parsing failure.",
                UserWarning,
                stacklevel=2,
            )
            return raw_data

        return _process_jkp_data(
            raw_data,
            date_col="eom",
            frequency="monthly",
            start_date=start_date,
            end_date=end_date,
        )

    if weighting not in ("vw_cap", "vw", "ew"):
        raise ValueError("'weighting' must be one of 'vw_cap', 'vw', 'ew'.")

    if dataset == "industry" and frequency == "daily":
        raise ValueError(
            "The 'industry' dataset is only available at monthly "
            "frequency. Set frequency='monthly'."
        )

    if dataset == "industry":
        if not isinstance(classification, str):
            raise ValueError("'classification' must be a single string.")
    else:
        if isinstance(factors, str):
            factors = [factors]
        if (
            not isinstance(factors, (list, tuple))
            or not factors
            or not all(isinstance(f, str) for f in factors)
        ):
            raise ValueError(
                "'factors' must be a non-empty string or list of strings."
            )

    try:
        availability = _fetch_jkp_availability()
    except Exception:
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()

    selector = (
        [classification]
        if dataset == "industry"
        else list(dict.fromkeys(factors))
    )
    _validate_jkp_selection(availability, dataset, region, selector, frequency)

    urls = [
        _build_jkp_url(dataset, region, s, frequency, weighting)
        for s in selector
    ]

    try:
        raw_files = [_download_jkp_file(url) for url in urls]
    except Exception:
        raw_files = [pl.DataFrame()]

    # A partial table could pass for the full selection, so any failed
    # or empty file empties the result.
    if any(f.is_empty() for f in raw_files):
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()

    # Selections can overlap, e.g. 'be_me' and 'all_factors'. Each file
    # infers its own column types, so the files are combined with the
    # common supertype of each column.
    raw_data = pl.concat(raw_files, how="diagonal_relaxed").unique(
        maintain_order=True
    )

    data_frequency = "monthly" if dataset == "industry" else frequency
    processed_data = _process_jkp_data(
        raw_data,
        date_col="date",
        frequency=data_frequency,
        start_date=start_date,
        end_date=end_date,
    )

    if dataset == "portfolios" and "pf" in processed_data.columns:
        processed_data = processed_data.with_columns(
            pl.col("pf").cast(pl.Int64)
        )

    return processed_data


# %% Baker-Wurgler

_BAKER_WURGLER_URL = "https://pages.stern.nyu.edu/~jwurgler/data/SENTIMENT.xlsx"

# Source columns (lower case) and their names in the result.
_BAKER_WURGLER_COLUMNS = {
    "sent": "sentiment",
    "sent_orth": "sentiment_orth",
    "pdnd": "pdnd",
    "ripo": "ripo",
    "nipo": "nipo",
    "cefd": "cefd",
    "s": "s",
    "indpro": "indpro",
    "consdur": "consdur",
    "consnon": "consnon",
    "consserv": "consserv",
    "recess": "recess",
    "employ": "employ",
    "cpi": "cpi",
}


def _read_baker_wurgler_file(url: str) -> pl.DataFrame:
    """
    Download and read the sheet 'DATA' of the Baker-Wurgler file.

    Parameters
    ----------
    url : str
        The URL of the Excel file.

    Returns
    -------
    pl.DataFrame
        The sheet with all columns as strings.
    """
    for attempt in range(3):
        response = requests.get(url, impersonate="chrome", timeout=60)
        # Retry transient errors (too many requests, unavailable).
        if response.status_code not in (429, 503) or attempt == 2:
            break
        time.sleep(2**attempt)
    response.raise_for_status()
    return pl.read_excel(
        io.BytesIO(response.content),
        sheet_name="DATA",
        infer_schema_length=0,
    )


def download_data_baker_wurgler(
    dataset: str = "sentiment_monthly",
    start_date: str = None,
    end_date: str = None,
    url: str = _BAKER_WURGLER_URL,
) -> pl.DataFrame:
    """
    Download and process the Baker-Wurgler investor sentiment index.

    Downloads and processes the monthly investor sentiment index of
    Baker and Wurgler (2006, 2007) from
    `Jeffrey Wurgler's website <https://pages.stern.nyu.edu/~jwurgler/>`_.
    The function reads the 'DATA' sheet of the source Excel file, aligns
    the date to the beginning of the month, renames the columns to the
    package conventions, and optionally filters the data based on a
    provided date range.

    The source is an Excel file, so the function requires the optional
    'fastexcel' package ('pip install tidyfinance[excel]'). The
    sentiment index is now based on five proxies: NYSE turnover, one of
    the six original proxies, has been dropped. The authors advise
    against using the series to measure changes in sentiment, as they
    are low-frequency level indicators.

    Parameters
    ----------
    dataset : str, default 'sentiment_monthly'
        The dataset to download. Currently only 'sentiment_monthly'.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    url : str, optional
        The URL of the Excel file with the sentiment data.

    Returns
    -------
    pl.DataFrame
        A data frame with the columns 'date' (aligned to the beginning
        of the month), 'sentiment' (the sentiment index, 'SENT'),
        'sentiment_orth' (the sentiment index based on proxies
        orthogonalized with respect to macroeconomic indicators,
        'SENT_ORTH'), the sentiment proxies 'pdnd' (dividend premium),
        'ripo' (first-day IPO returns), 'nipo' (IPO volume), 'cefd'
        (closed-end fund discount), and 's' (equity share in new
        issues), and the macroeconomic indicators 'indpro' (industrial
        production), 'consdur', 'consnon', and 'consserv' (nominal
        durables, nondurables, and services consumption), 'recess'
        (NBER recession indicator), 'employ' (employment), and 'cpi'
        (consumer price index). Values are as of the end of the month
        and missing where the source has no data. The data is filtered
        by the specified date range if 'start_date' and 'end_date' are
        provided.

    Raises
    ------
    ValueError
        If 'dataset' is not supported, or if the Excel file lacks a
        required column.
    ImportError
        If the optional 'fastexcel' package is not installed.

    References
    ----------
    Baker, M., and Wurgler, J. (2006). Investor sentiment and the
    cross-section of stock returns. Journal of Finance, 61(4),
    1645-1680. https://doi.org/10.1111/j.1540-6261.2006.00885.x

    Baker, M., and Wurgler, J. (2007). Investor sentiment in the stock
    market. Journal of Economic Perspectives, 21(2), 129-152.
    https://doi.org/10.1257/jep.21.2.129

    Examples
    --------
    ```python
    from tidyfinance import download_data_baker_wurgler
    download_data_baker_wurgler(
        start_date='2020-01-01', end_date='2020-12-31'
    )
    ```
    """
    if dataset != "sentiment_monthly":
        raise ValueError("'dataset' must be 'sentiment_monthly'.")

    _check_excel_reader("the Baker-Wurgler Excel file")

    start_date, end_date = _validate_dates(start_date, end_date)

    try:
        raw_data = _read_baker_wurgler_file(url)
    except Exception:
        raw_data = pl.DataFrame()

    if raw_data.is_empty():
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return raw_data

    # Match the source columns case-insensitively, as their
    # capitalization differs (e.g. 'SENT' and 'pdnd').
    raw_data = raw_data.rename({col: col.lower() for col in raw_data.columns})
    missing_columns = [
        col
        for col in ["yearmo", *_BAKER_WURGLER_COLUMNS]
        if col not in raw_data.columns
    ]
    if missing_columns:
        raise ValueError(
            "The Baker-Wurgler data has an unexpected layout. Missing "
            f"columns: {missing_columns}."
        )

    processed_data = raw_data.filter(pl.col("yearmo").is_not_null()).select(
        pl.col("yearmo")
        .cast(pl.Float64)
        .cast(pl.Int64)
        .cast(pl.String)
        .str.to_date("%Y%m")
        .alias("date"),
        *[
            pl.col(source).cast(pl.Float64, strict=False).alias(name)
            for source, name in _BAKER_WURGLER_COLUMNS.items()
        ],
    )

    if start_date and end_date:
        filtered_data = processed_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

        if filtered_data.is_empty():
            available_start = processed_data.get_column("date").min()
            available_end = processed_data.get_column("date").max()
            warnings.warn(
                "The requested date range lies outside the available "
                "Baker-Wurgler data. Available data range: "
                f"{available_start} to {available_end}.",
                UserWarning,
                stacklevel=2,
            )

        processed_data = filtered_data

    return processed_data


# %% Economic Policy Uncertainty

_EPU_URL = (
    "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx"
)

_EPU_SHEETS = {
    "epu_monthly": "Main News Index",
    "epu_three_component_monthly": "Legacy Three Component EPU",
}

_EPU_COLUMNS = {
    "epu_monthly": {"epu": "News_Based_Policy_Uncert_Index"},
    "epu_three_component_monthly": {
        "epu": "Three_Component_Index",
        "epu_news": "News_Based_Policy_Uncert_Index",
        "fed_state_local_exp_disagreement": "FedStateLocal_Ex_disagreement",
        "cpi_disagreement": "CPI_disagreement",
        "tax_expiration": "Tax_expiration",
    },
}


def _read_epu_file(url: str, sheet: str) -> pl.DataFrame:
    """
    Download and read a sheet of the Economic Policy Uncertainty file.

    Parameters
    ----------
    url : str
        The URL of the Excel file.
    sheet : str
        The name of the sheet to read.

    Returns
    -------
    pl.DataFrame
        The sheet with all columns as strings.
    """
    for attempt in range(3):
        response = requests.get(url, impersonate="chrome", timeout=60)
        # Retry transient errors (too many requests, unavailable).
        if response.status_code not in (429, 503) or attempt == 2:
            break
        time.sleep(2**attempt)
    response.raise_for_status()
    return pl.read_excel(
        io.BytesIO(response.content),
        sheet_name=sheet,
        infer_schema_length=0,
    )


def download_data_epu(
    dataset: str = "epu_monthly",
    start_date: str = None,
    end_date: str = None,
    url: str = _EPU_URL,
) -> pl.DataFrame:
    """
    Download and process the Economic Policy Uncertainty index.

    Downloads and processes the monthly US Economic Policy Uncertainty
    (EPU) index of Baker, Bloom, and Davis (2016) from
    `the website of the authors
    <https://www.policyuncertainty.com/us_monthly.html>`_. The function
    reads the source Excel file, builds a date at the beginning of each
    month, renames the columns to the package conventions, sorts the
    data by date, and optionally filters it based on a provided date
    range.

    The news-based index counts the articles in ten large US
    newspapers that contain terms on the economy, policy, and
    uncertainty. It is normalized to a mean of about 100 from 1985 to
    2009. The source is an Excel file, so the function requires the
    optional 'fastexcel' package ('pip install tidyfinance[excel]').

    Parameters
    ----------
    dataset : str, default 'epu_monthly'
        The dataset to download: 'epu_monthly', the news-based index
        from 1900 (sheet 'Main News Index'), or
        'epu_three_component_monthly', the legacy three-component index
        from 1985 and its components (sheet 'Legacy Three Component
        EPU').
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    url : str, optional
        The URL of the Excel file with the EPU data.

    Returns
    -------
    pl.DataFrame
        A data frame sorted by 'date' (the beginning of the month). For
        'epu_monthly', it has one more column, 'epu' (the news-based
        index, 'News_Based_Policy_Uncert_Index'). For
        'epu_three_component_monthly', it has the columns 'epu' (the
        three-component index, 'Three_Component_Index'), 'epu_news'
        (its news-based component), 'fed_state_local_exp_disagreement'
        (disagreement among forecasters about federal, state, and local
        government purchases), 'cpi_disagreement' (disagreement about
        inflation), and 'tax_expiration' (the dollar value of expiring
        tax provisions). The data is filtered by the specified date
        range if 'start_date' and 'end_date' are provided.

    Raises
    ------
    ValueError
        If 'dataset' is not supported, or if the Excel file lacks a
        required column.
    ImportError
        If the optional 'fastexcel' package is not installed.

    References
    ----------
    Baker, S. R., Bloom, N., and Davis, S. J. (2016). Measuring economic
    policy uncertainty. Quarterly Journal of Economics, 131(4),
    1593-1636. https://doi.org/10.1093/qje/qjw024

    Examples
    --------
    ```python
    from tidyfinance import download_data_epu
    download_data_epu(start_date='2020-01-01', end_date='2020-12-31')
    download_data_epu('epu_three_component_monthly')
    ```
    """
    if not isinstance(dataset, str) or dataset not in _EPU_SHEETS:
        raise ValueError(
            "'dataset' must be one of "
            f"{', '.join(repr(d) for d in _EPU_SHEETS)}."
        )

    _check_excel_reader("the Economic Policy Uncertainty Excel file")

    start_date, end_date = _validate_dates(start_date, end_date)

    try:
        raw_data = _read_epu_file(url, _EPU_SHEETS[dataset])
    except Exception:
        raw_data = pl.DataFrame()

    if raw_data.is_empty():
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return raw_data

    value_columns = _EPU_COLUMNS[dataset]
    missing_columns = [
        col
        for col in ["Year", "Month", *value_columns.values()]
        if col not in raw_data.columns
    ]
    if missing_columns:
        raise ValueError(
            "The Economic Policy Uncertainty data has an unexpected "
            f"layout. Missing columns: {missing_columns}."
        )

    # The last row of each sheet is a source note without a month.
    processed_data = (
        raw_data.filter(pl.col("Month").is_not_null())
        .select(
            pl.date(
                pl.col("Year").cast(pl.Float64).cast(pl.Int32),
                pl.col("Month").cast(pl.Float64).cast(pl.Int8),
                1,
            ).alias("date"),
            *[
                pl.col(source).cast(pl.Float64).alias(name)
                for name, source in value_columns.items()
            ],
        )
        .sort("date")
    )

    if start_date and end_date:
        filtered_data = processed_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

        if filtered_data.is_empty():
            available_start = processed_data.get_column("date").min()
            available_end = processed_data.get_column("date").max()
            warnings.warn(
                "The requested date range lies outside the available "
                "Economic Policy Uncertainty data. Available data range: "
                f"{available_start} to {available_end}.",
                UserWarning,
                stacklevel=2,
            )

        processed_data = filtered_data

    return processed_data


# %% Ludvigson

_LUDVIGSON_PAGE_URL = (
    "https://www.sydneyludvigson.com/macro-and-financial-uncertainty-indexes"
)

# Result columns and the start of the names of the Excel files.
_LUDVIGSON_SERIES = {
    "unc_macro": "Macro",
    "unc_fin": "Financial",
    "unc_real": "Real",
}


def _get_with_retries(url: str):
    """
    Download a URL, retrying transient errors.

    Parameters
    ----------
    url : str
        The URL to download.

    Returns
    -------
    curl_cffi.requests.Response
        The response.

    Raises
    ------
    curl_cffi.requests.exceptions.HTTPError
        If the download fails.
    """
    for attempt in range(3):
        response = requests.get(url, impersonate="chrome", timeout=60)
        # Retry transient errors (too many requests, unavailable).
        if response.status_code not in (429, 503) or attempt == 2:
            break
        time.sleep(2**attempt)
    response.raise_for_status()
    return response


def _read_ludvigson_page(page_url: str) -> str:
    """
    Download the website that links to the uncertainty data.

    Parameters
    ----------
    page_url : str
        The URL of the website.

    Returns
    -------
    str
        The website as text.
    """
    return _get_with_retries(page_url).text


def _find_ludvigson_zip_url(page: str, page_url: str) -> str:
    """
    Find the link to the ZIP file of the uncertainty data.

    Parameters
    ----------
    page : str
        The website as text.
    page_url : str
        The URL of the website, to resolve relative links.

    Returns
    -------
    str
        The absolute URL of the ZIP file.

    Raises
    ------
    ValueError
        If the website has no link to the ZIP file.
    """
    match = re.search(r'href="([^"]*MacroFinanceUncertainty[^"]*\.zip)"', page)
    if match is None:
        raise ValueError(
            "Can't find the link to the uncertainty data on "
            f"{page_url}. Copy the link to the ZIP file from the website "
            "and pass it via 'url'."
        )

    href = match.group(1)
    if re.match(r"https?://", href):
        return href
    origin = re.match(r"https?://[^/]+", page_url).group(0)
    return f"{origin}/{href.lstrip('/')}"


def _read_ludvigson_files(url: str) -> dict:
    """
    Download and read the Excel files of the uncertainty data.

    Parameters
    ----------
    url : str
        The URL of the ZIP file.

    Returns
    -------
    dict of str to pl.DataFrame
        The first sheet of each Excel file, keyed by the start of the
        file name ('Macro', 'Financial', 'Real').
    """
    content = _get_with_retries(url).content
    files = {}
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for member in archive.namelist():
            name = member.rsplit("/", 1)[-1]
            if re.search(r"Uncertainty.*\.xlsx$", name):
                key = re.sub(r"Uncertainty.*$", "", name)
                files[key] = pl.read_excel(
                    io.BytesIO(archive.read(member)), sheet_id=1
                )
    return files


def download_data_ludvigson(
    dataset: str = "uncertainty_monthly",
    horizon: int = 1,
    start_date: str = None,
    end_date: str = None,
    url: str = None,
    page_url: str = _LUDVIGSON_PAGE_URL,
) -> pl.DataFrame:
    """
    Download the macro, financial, and real uncertainty indexes.

    Downloads and processes the monthly macro, financial, and real
    uncertainty indexes of Jurado, Ludvigson, and Ng (2015) and
    Ludvigson, Ma, and Ng (2021) from Sydney Ludvigson's website (see
    'page_url'). The function finds the link to the current ZIP file on
    the website, reads the three Excel files in it, aligns the date to
    the beginning of the month, and optionally filters the data based
    on a provided date range.

    The indexes measure uncertainty as the common volatility of the
    forecast errors of many time series: macro uncertainty of the whole
    economy, financial uncertainty of financial series such as returns
    and valuation ratios, and real uncertainty of real series such as
    output, employment, and consumption. The authors update them about
    twice a year, and the name of the ZIP file changes with each
    update, so the function reads the link from the website instead of
    a fixed address. The source files are Excel files, so the function
    requires the optional 'fastexcel' package
    ('pip install tidyfinance[excel]').

    Parameters
    ----------
    dataset : str, default 'uncertainty_monthly'
        The dataset to download. Currently only 'uncertainty_monthly'.
    horizon : int, default 1
        The forecast horizon in months: 1, 3, or 12. Uncertainty over
        longer horizons is higher, so compare values only for the same
        horizon.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        is returned.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        is returned.
    url : str, optional
        The URL of the ZIP file with the data. If not provided, the
        link is read from 'page_url'. Pass it if the website changes
        and the link cannot be found.
    page_url : str, optional
        The URL of the website that links to the ZIP file.

    Returns
    -------
    pl.DataFrame
        A data frame with the columns 'date' (the beginning of the
        month), 'unc_macro' (macro uncertainty), 'unc_fin' (financial
        uncertainty), and 'unc_real' (real uncertainty) for the chosen
        'horizon'. The data is filtered by the specified date range if
        'start_date' and 'end_date' are provided.

    Raises
    ------
    ValueError
        If 'dataset' or 'horizon' is not supported, if the website has
        no link to the data, or if the Excel files have an unexpected
        layout.
    ImportError
        If the optional 'fastexcel' package is not installed.

    References
    ----------
    Jurado, K., Ludvigson, S. C., and Ng, S. (2015). Measuring
    uncertainty. American Economic Review, 105(3), 1177-1216.
    https://doi.org/10.1257/aer.20131193

    Ludvigson, S. C., Ma, S., and Ng, S. (2021). Uncertainty and
    business cycles: Exogenous impulse or endogenous response? American
    Economic Journal: Macroeconomics, 13(4), 369-410.
    https://doi.org/10.1257/mac.20190171

    Examples
    --------
    ```python
    from tidyfinance import download_data_ludvigson
    download_data_ludvigson(start_date='2020-01-01', end_date='2020-12-31')
    download_data_ludvigson(horizon=12)
    ```
    """
    if dataset != "uncertainty_monthly":
        raise ValueError("'dataset' must be 'uncertainty_monthly'.")
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, numbers.Real)
        or horizon not in (1, 3, 12)
    ):
        raise ValueError("'horizon' must be 1, 3, or 12.")

    _check_excel_reader("the uncertainty Excel files")

    start_date, end_date = _validate_dates(start_date, end_date)

    if url is None:
        try:
            page = _read_ludvigson_page(page_url)
        except Exception:
            warnings.warn(
                "Returning an empty dataset due to a download or parsing failure.",
                UserWarning,
                stacklevel=2,
            )
            return pl.DataFrame()
        url = _find_ludvigson_zip_url(page, page_url)

    try:
        raw_data = _read_ludvigson_files(url)
    except Exception:
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()

    column = f"h={int(horizon)}"
    processed = []
    for name, series in _LUDVIGSON_SERIES.items():
        data = raw_data.get(series)
        if data is None or not {"Date", column} <= set(data.columns):
            raise ValueError(
                "The uncertainty data has an unexpected layout. Expected "
                f"a file '{series}Uncertainty...xlsx' with the columns "
                f"'Date' and '{column}'."
            )
        processed.append(
            data.filter(pl.col("Date").is_not_null()).select(
                pl.col("Date").cast(pl.Date).dt.truncate("1mo").alias("date"),
                pl.col(column).cast(pl.Float64).alias(name),
            )
        )

    processed_data = processed[0]
    for data in processed[1:]:
        processed_data = processed_data.join(
            data, on="date", how="full", coalesce=True
        )
    processed_data = processed_data.sort("date")

    if start_date and end_date:
        filtered_data = processed_data.filter(
            pl.col("date").is_between(start_date, end_date)
        )

        if filtered_data.is_empty():
            available_start = processed_data.get_column("date").min()
            available_end = processed_data.get_column("date").max()
            warnings.warn(
                "The requested date range lies outside the available "
                "uncertainty data. Available data range: "
                f"{available_start} to {available_end}.",
                UserWarning,
                stacklevel=2,
            )

        processed_data = filtered_data

    return processed_data


# %% Damodaran

_DAMODARAN_URL = "https://pages.stern.nyu.edu/~adamodar/pc/"

# Regions of Damodaran's data library and the stems of their file names.
_DAMODARAN_REGIONS = {
    "us": "wacc",
    "europe": "waccEurope",
    "japan": "waccJapan",
    "emerging": "waccemerg",
    "global": "waccGlobal",
    "china": "waccChina",
    "india": "waccIndia",
    "rest": "waccRest",
}

# Column headers of the industry table and their output names.
_DAMODARAN_WACC_COLUMNS = {
    "Industry Name": "industry",
    "Number of Firms": "number_of_firms",
    "Beta": "beta",
    "Cost of Equity": "cost_of_equity",
    "E/(D+E)": "equity_to_capital",
    "Std Dev in Stock": "sd_stock",
    "Cost of Debt": "cost_of_debt",
    "Tax Rate": "tax_rate",
    "After-tax Cost of Debt": "after_tax_cost_of_debt",
    "D/(D+E)": "debt_to_capital",
    "Cost of Capital": "wacc",
}

_DAMODARAN_WACC_OUTPUT = [
    "region",
    "year",
    "industry",
    "number_of_firms",
    "beta",
    "cost_of_equity",
    "equity_to_capital",
    "sd_stock",
    "cost_of_debt",
    "tax_rate",
    "after_tax_cost_of_debt",
    "debt_to_capital",
    "wacc",
    "wacc_local",
]


def _check_excel_reader(files: str) -> None:
    """Raise an ImportError if the optional Excel reader is missing.

    Parameters
    ----------
    files : str
        The files to read, named in the message, e.g. "Damodaran's
        Excel files".

    Raises
    ------
    ImportError
        If 'fastexcel', the engine of 'polars.read_excel', is not
        installed.
    """
    try:
        import fastexcel  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f"Reading {files} requires the optional 'fastexcel' package. "
            "Install it via 'pip install tidyfinance[excel]'."
        ) from e


def _read_excel_sheets(content: bytes) -> dict:
    """Read every sheet of an Excel workbook as text, without a header.

    Parameters
    ----------
    content : bytes
        Content of the workbook ('.xls' or '.xlsx').

    Returns
    -------
    dict of str to pl.DataFrame
        One data frame per sheet, keyed by sheet name, with all columns
        as strings and named 'column_1', 'column_2', ... in order.
    """
    return pl.read_excel(
        io.BytesIO(content),
        sheet_id=0,
        has_header=False,
        infer_schema_length=0,
        raise_if_empty=False,
    )


def _damodaran_data_year(value) -> int | None:
    """Year of the data from the 'Date updated:' cell of a workbook.

    Damodaran updates the data each January with the data at the end
    of the previous year, so the data year is the year of the update
    minus one.

    Parameters
    ----------
    value : str or None
        Content of the cell: an Excel date serial (e.g. '46027') or an
        ISO date (e.g. '2026-01-05 00:00:00').

    Returns
    -------
    int or None
        The data year, or None if the cell holds no date.
    """
    if value is None:
        return None
    text = str(value).strip()
    try:
        serial = float(text)
    except ValueError:
        try:
            updated = dt.date.fromisoformat(text[:10])
        except ValueError:
            return None
    else:
        updated = dt.date(1899, 12, 30) + dt.timedelta(days=serial)
    return updated.year - 1


def _parse_damodaran_wacc(content: bytes) -> pl.DataFrame:
    """Parse a Damodaran WACC workbook.

    The position of the sheet and of the header row differ across
    years, so every sheet is searched for the row that starts with
    'Industry Name'. The column headers are matched by name; the cost
    of capital in local currency is named after the currency, e.g.
    'Cost of Capital (Euros)', and becomes 'wacc_local'.

    Parameters
    ----------
    content : bytes
        Content of the workbook.

    Returns
    -------
    pl.DataFrame
        The columns 'year' (from the update date, null if the file has
        none) and the renamed WACC columns, one row per industry.

    Raises
    ------
    ValueError
        If no sheet holds the industry table, or if a required column
        is missing.
    """
    raw_data = None
    for sheet in _read_excel_sheets(content).values():
        if sheet.width > 0 and "Industry Name" in sheet.to_series(0).to_list():
            raw_data = sheet
            break

    if raw_data is None:
        raise ValueError("Could not find the industry table in the workbook.")

    labels = raw_data.to_series(0).to_list()
    values = raw_data.to_series(1).to_list() if raw_data.width > 1 else []
    data_year = None
    for label, value in zip(labels, values):
        if label == "Date updated:":
            data_year = _damodaran_data_year(value)
            break

    header_row = labels.index("Industry Name")
    header = [
        re.sub(r"\s+", " ", cell).strip() if cell is not None else None
        for cell in raw_data.row(header_row)
    ]
    new_names = []
    for cell in header:
        if cell is not None and re.fullmatch(r"Cost of Capital \(.+\)", cell):
            new_names.append("wacc_local")
        else:
            new_names.append(_DAMODARAN_WACC_COLUMNS.get(cell))

    missing_columns = [
        name
        for name in _DAMODARAN_WACC_COLUMNS.values()
        if name not in new_names
    ]
    if missing_columns:
        raise ValueError(f"Missing columns: {', '.join(missing_columns)}")

    processed_data = raw_data.slice(header_row + 1).select(
        pl.col(column).alias(name)
        for column, name in zip(raw_data.columns, new_names)
        if name is not None
    )
    if "wacc_local" not in processed_data.columns:
        processed_data = processed_data.with_columns(
            pl.lit(None, dtype=pl.String).alias("wacc_local")
        )

    numeric = [c for c in processed_data.columns if c != "industry"]
    return (
        processed_data.filter(
            pl.col("industry").is_not_null()
            & pl.col("number_of_firms").is_not_null()
        )
        .with_columns(
            pl.col("industry").str.strip_chars(),
            *[
                pl.col(c).str.strip_chars().cast(pl.Float64, strict=False)
                for c in numeric
            ],
        )
        .with_columns(pl.col("number_of_firms").cast(pl.Int64, strict=False))
        .select(pl.lit(data_year, dtype=pl.Int64).alias("year"), pl.all())
    )


def _download_damodaran_file(file_path: str) -> pl.DataFrame | None:
    """Download and parse one Damodaran WACC file.

    Parameters
    ----------
    file_path : str
        Path of the file relative to 'pc/' in the data library, e.g.
        'datasets/wacc.xls' or 'archives/wacc20.xls'.

    Returns
    -------
    pl.DataFrame or None
        The parsed file, or None if the file does not exist (HTTP 404)
        or the download fails. Other failures are reported with a
        warning.
    """
    url = _DAMODARAN_URL + file_path

    response = None
    error = None
    for attempt in range(3):
        try:
            response = requests.get(url, impersonate="chrome", timeout=60)
        except Exception as e:
            error = e
            response = None
        else:
            # Retry transient errors (too many requests, unavailable).
            if response.status_code not in (429, 503):
                break
        if attempt < 2:
            time.sleep(2**attempt)

    if response is None:
        warnings.warn(
            "Failed to download or process the resource. The resource may "
            "not be available, or the URL may have changed. "
            f"Error message: {error}",
            UserWarning,
            stacklevel=2,
        )
        return None
    # Missing years return 404, which the caller reports in one warning.
    if response.status_code == 404:
        return None
    if response.status_code >= 400:
        warnings.warn(
            f"Failed to download {url} (HTTP status {response.status_code}).",
            UserWarning,
            stacklevel=2,
        )
        return None

    try:
        return _parse_damodaran_wacc(response.content)
    except Exception as e:
        warnings.warn(
            "Failed to download or process the resource. The resource may "
            "not be available, or the URL may have changed. "
            f"Error message: {e}",
            UserWarning,
            stacklevel=2,
        )
        return None


def download_data_damodaran(
    dataset: str = "wacc",
    region="us",
    year=None,
) -> pl.DataFrame:
    """
    Download and process Damodaran industry data.

    Downloads industry averages from Aswath Damodaran's data library
    (https://pages.stern.nyu.edu/~adamodar/New_Home_Page/data.html).
    Currently, the cost of capital (WACC) by industry is supported via
    'dataset="wacc"'. The source files are Excel workbooks, so the
    function requires the optional 'fastexcel' package
    ('pip install tidyfinance[excel]').

    Damodaran updates the data each January with the data at the end
    of the previous year. The 'year' column refers to that previous
    year, e.g., the file published in January 2026 has 'year=2025'.
    Earlier years are read from the archive of the data library. The
    archive starts in 1998 for the US, in 2013 for Europe, Japan,
    emerging markets, global, China, and India, and in 2015 for
    Australia, New Zealand, and Canada. China and India skip some
    years.

    Parameters
    ----------
    dataset : str, default 'wacc'
        The dataset to download. Currently only 'wacc'.
    region : str or list of str, default 'us'
        One or more regions: 'us', 'europe', 'japan', 'emerging',
        'global', 'china', 'india', or 'rest' (Australia, New Zealand,
        and Canada).
    year : int or list of int, optional
        One or more years. If not provided, the most recent data is
        returned. Years that are not available are skipped with a
        warning.

    Returns
    -------
    pl.DataFrame
        One row per region, year, and industry with the columns
        'region', 'year', 'industry', 'number_of_firms', 'beta',
        'cost_of_equity', 'equity_to_capital' (E/(D+E)), 'sd_stock'
        (standard deviation of stock returns), 'cost_of_debt',
        'tax_rate', 'after_tax_cost_of_debt', 'debt_to_capital'
        (D/(D+E)), 'wacc' (cost of capital in US dollars), and
        'wacc_local' (cost of capital in local currency, null where the
        source file does not provide it). Rates are decimals. The rows
        'Total Market' and, in recent files, 'Total Market (without
        financials)' hold the market-wide averages.

    Raises
    ------
    ImportError
        If the optional 'fastexcel' package is not installed.
    ValueError
        If 'dataset', 'region', or 'year' is not supported.

    Examples
    --------
    ```python
    from tidyfinance import download_data
    download_data('Damodaran', 'wacc')
    download_data(
        'Damodaran', 'wacc', region=['us', 'europe'], year=range(2020, 2025)
    )
    ```
    """
    _check_excel_reader("Damodaran's Excel files")

    if not isinstance(dataset, str) or dataset != "wacc":
        raise ValueError(
            f"Unsupported Damodaran dataset: {dataset!r}. "
            "Supported datasets: 'wacc'."
        )

    regions = [region] if isinstance(region, str) else list(region)
    unsupported = [
        r
        for r in regions
        if not isinstance(r, str) or r not in _DAMODARAN_REGIONS
    ]
    if not regions or unsupported:
        raise ValueError(
            f"Unsupported region(s): {unsupported}. "
            f"Supported regions: {list(_DAMODARAN_REGIONS)}."
        )
    regions = list(dict.fromkeys(regions))

    years = None
    if year is not None:
        years = [year] if isinstance(year, numbers.Real) else list(year)
        if not years or not all(
            isinstance(y, numbers.Real)
            and not isinstance(y, bool)
            and float(y).is_integer()
            for y in years
        ):
            raise ValueError("'year' must be one or more whole numbers.")
        years = sorted({int(y) for y in years})

    results = []
    missing = []

    for r in regions:
        stem = _DAMODARAN_REGIONS[r]

        if years is None:
            wacc = _download_damodaran_file(f"datasets/{stem}.xls")
            if wacc is None:
                missing.append(r)
            else:
                results.append(wacc.with_columns(region=pl.lit(r)))
            continue

        unresolved = []
        for y in years:
            wacc = _download_damodaran_file(
                f"archives/{stem}{y % 100:02d}.xls"
            )
            if wacc is None:
                unresolved.append(y)
            else:
                results.append(
                    wacc.with_columns(
                        region=pl.lit(r),
                        year=pl.lit(y, dtype=pl.Int64),
                    )
                )

        # The most recent year is not archived yet, so look it up in the
        # current file.
        if unresolved:
            wacc = _download_damodaran_file(f"datasets/{stem}.xls")
            if (
                wacc is not None
                and wacc.height > 0
                and wacc["year"][0] in unresolved
            ):
                results.append(wacc.with_columns(region=pl.lit(r)))
                unresolved.remove(wacc["year"][0])
        missing.extend(f"{r} ({y})" for y in unresolved)

    if missing:
        warnings.warn(
            f"No Damodaran data available for {', '.join(missing)}.",
            UserWarning,
            stacklevel=2,
        )

    if not results:
        warnings.warn(
            "Returning an empty dataset due to a download or parsing failure.",
            UserWarning,
            stacklevel=2,
        )
        return pl.DataFrame()

    return (
        pl.concat(results, how="diagonal_relaxed")
        .with_columns(pl.col("year").cast(pl.Int64))
        .select(_DAMODARAN_WACC_OUTPUT)
    )
