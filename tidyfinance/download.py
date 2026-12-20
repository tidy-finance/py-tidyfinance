"""Download dispatcher for tidyfinance."""

import warnings

import polars as pl

from .download_open_source import (
    download_data_baker_wurgler,
    download_data_constituents,
    download_data_damodaran,
    download_data_epu,
    download_data_factors_ff,
    download_data_factors_q,
    download_data_fred,
    download_data_fred_md,
    download_data_jkp,
    download_data_ludvigson,
    download_data_macro_predictors,
    download_data_osap,
    download_data_pastor_stambaugh,
    download_data_stambaugh_yuan,
    download_data_stock_prices,
)
from .download_pseudo import _simulate_pseudo_data
from .download_tidy_finance import (
    _SUPPORTED_DATASETS_HF,
    download_data_huggingface,
    download_data_risk_free,
)
from .download_wrds import download_data_wrds
from .supported_datasets import (
    _check_supported_domain,
    _is_legacy_type,
    _parse_type_to_domain_dataset,
    _resolve_domain_alias,
)


def download_data(
    domain: str = None,
    dataset: str = None,
    start_date: str = None,
    end_date: str = None,
    type: str = None,
    **kwargs,
) -> pl.DataFrame:
    """
    Download and process data based on domain and dataset.

    Downloads and processes data based on the specified domain (e.g.,
    Fama-French factors, Global Q factors, or macro predictors), dataset,
    and date range. The function checks whether the specified domain is
    supported and then delegates to the appropriate function for
    downloading and processing the data.

    Parameters
    ----------
    domain : str
        The domain of the dataset to download, given as one of the
        canonical names returned by 'list_supported_datasets()':
        'Fama-French', 'Global Q', 'Goyal-Welch', 'WRDS', 'Pseudo Data',
        'Index Constituents', 'FRED', 'Stock Prices',
        'Open Source Asset Pricing', 'Global Factor Data',
        'Pastor-Stambaugh', 'Stambaugh-Yuan', 'Baker-Wurgler',
        'Economic Policy Uncertainty', 'Ludvigson', 'Damodaran',
        'Tidy Finance'. The
        previous short names (e.g. 'famafrench', 'wrds', 'pseudo') are
        still accepted but deprecated and will be removed in a future
        release.
    dataset : str, optional
        The specific dataset to download within the domain.
    start_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the start date for the data. If not provided, the full dataset
        or a subset is returned, depending on the dataset type.
    end_date : str, optional
        A character string or date in 'YYYY-MM-DD' format specifying
        the end date for the data. If not provided, the full dataset
        or a subset is returned, depending on the dataset type.
    type : str, optional
        Deprecated. Use 'domain' and 'dataset' instead. If provided, a
        DeprecationWarning is emitted and the legacy type is
        translated to a ('domain', 'dataset') pair via
        'list_supported_datasets'.
    **kwargs
        Additional arguments passed to specific download functions
        depending on 'domain'. For instance, if 'domain' is
        'Index Constituents', arguments are passed to
        'download_data_constituents'. If 'domain' is
        'Global Factor Data', the 'dataset' argument and arguments
        such as 'region', 'factors', 'classification', 'frequency',
        and 'weighting' are passed to 'download_data_jkp'. If
        'domain' is 'Tidy Finance' and
        'dataset' is 'factor_library', arguments are either filter
        inputs (e.g., 'sorting_variable', 'rebalancing', 'fill_all') or
        an explicit 'ids' vector that bypasses the grid filter and
        downloads the specified portfolios directly via
        'download_factor_library_ids'; see
        'download_data_huggingface' for details. If 'domain' is
        'Damodaran', arguments such as 'region' and 'year' are passed to
        'download_data_damodaran', which selects years via 'year'
        instead of 'start_date' and 'end_date'. If 'domain' is
        'Open Source Asset Pricing', 'dataset' is one of
        'long_short_returns' (the default), 'signal_doc', 'predictors',
        or 'signed_predictors', 'release' selects the data release on
        Hugging Face, 'signals' selects factors or predictors, and
        'sheet_id' downloads long-short returns from Google Drive
        instead; see 'download_data_osap'. If 'domain' is 'Ludvigson',
        'horizon' selects the forecast horizon of 1, 3, or 12 months;
        see 'download_data_ludvigson'. If 'domain' is 'WRDS'
        or 'Pseudo Data', 'quiet=True' suppresses the messages about the
        WRDS connection and the download progress, or the pseudo-data
        notice.

    Returns
    -------
    pl.DataFrame
        A data frame with processed data, including dates and the
        relevant financial metrics, filtered by the specified date
        range. For 'Stock Prices', dates are trading days in the
        exchange's local time zone (UTC when Yahoo Finance omits it),
        and both start_date and end_date are inclusive.

    Examples
    --------
    ```python
    from tidyfinance import download_data
    download_data(
        'Fama-French',
        'Fama/French 5 Factors (2x3) [Daily]',
        '2000-01-01',
        '2020-12-31',
    )
    download_data(
        'Goyal-Welch', 'monthly', '2000-01-01', '2020-12-31'
    )
    download_data('Index Constituents', index='S&P 500')
    download_data('FRED', series=['GDP', 'CPIAUCNS'])
    download_data('Stock Prices', symbols=['AAPL', 'MSFT'])
    download_data(
        'Global Factor Data',
        region='usa',
        factors='mkt',
        start_date='2000-01-01',
        end_date='2020-12-31',
    )
    download_data(
        'Pastor-Stambaugh', '2020-01-01', '2020-12-31'
    )
    download_data(
        'Stambaugh-Yuan', 'monthly', '2015-01-01', '2016-12-31'
    )
    download_data(
        'Damodaran', 'wacc', region='europe', year=range(2020, 2025)
    )
    download_data(
        'Tidy Finance', 'risk_free', '2020-01-01', '2020-12-31'
    )
    download_data(
        'Tidy Finance',
        'high_frequency_sp500',
        '2007-07-26',
        '2007-07-27',
    )
    download_data(
        'Tidy Finance',
        'factor_library',
        sorting_variable='high52',
        rebalancing='annual',
    )
    download_data('Tidy Finance', 'factor_library', ids=[1, 2, 3])
    download_data('Tidy Finance', 'factor_library_grid')
    ```
    """
    if type is not None:
        warnings.warn(
            "'type' is deprecated; use 'domain' and 'dataset' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        domain, dataset = _parse_type_to_domain_dataset(type)

    if domain is not None and _is_legacy_type(domain):
        warnings.warn(
            "Passing a legacy 'type' string as 'domain' is deprecated; "
            "use 'domain' and 'dataset' instead. "
            "See list_supported_datasets() for the mapping.",
            DeprecationWarning,
            stacklevel=2,
        )
        domain, dataset = _parse_type_to_domain_dataset(domain)

    if domain is None:
        raise ValueError("Argument 'domain' is required.")

    domain = _resolve_domain_alias(domain)

    _check_supported_domain(domain)

    if domain == "Fama-French":
        processed_data = download_data_factors_ff(
            dataset=dataset, start_date=start_date, end_date=end_date
        )
    elif domain == "Global Q":
        processed_data = download_data_factors_q(
            dataset=dataset, start_date=start_date, end_date=end_date, **kwargs
        )
    elif domain == "Goyal-Welch":
        processed_data = download_data_macro_predictors(
            dataset=dataset, start_date=start_date, end_date=end_date, **kwargs
        )
    elif domain == "WRDS":
        processed_data = download_data_wrds(
            dataset=dataset, start_date=start_date, end_date=end_date, **kwargs
        )
    elif domain == "Index Constituents":
        processed_data = download_data_constituents(**kwargs)
    elif domain == "FRED":
        if dataset in ("FRED-MD", "FRED-QD"):
            # Curated McCracken-Ng databases (selected by 'vintage', not date-sliced).
            processed_data = download_data_fred_md(database=dataset, **kwargs)
        else:
            processed_data = download_data_fred(
                start_date=start_date, end_date=end_date, **kwargs
            )
    elif domain == "Stock Prices":
        processed_data = download_data_stock_prices(
            start_date=start_date, end_date=end_date, **kwargs
        )
    elif domain == "Open Source Asset Pricing":
        processed_data = download_data_osap(
            dataset=dataset if dataset is not None else "long_short_returns",
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    elif domain == "Global Factor Data":
        processed_data = download_data_jkp(
            dataset=dataset if dataset is not None else "factors",
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    elif domain == "Pastor-Stambaugh":
        processed_data = download_data_pastor_stambaugh(
            start_date=start_date, end_date=end_date, **kwargs
        )
    elif domain == "Stambaugh-Yuan":
        processed_data = download_data_stambaugh_yuan(
            dataset=dataset if dataset is not None else "monthly",
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    elif domain == "Baker-Wurgler":
        processed_data = download_data_baker_wurgler(
            dataset=dataset if dataset is not None else "sentiment_monthly",
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    elif domain == "Economic Policy Uncertainty":
        processed_data = download_data_epu(
            dataset=dataset if dataset is not None else "epu_monthly",
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    elif domain == "Ludvigson":
        processed_data = download_data_ludvigson(
            dataset=dataset if dataset is not None else "uncertainty_monthly",
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    elif domain == "Damodaran":
        processed_data = download_data_damodaran(
            dataset=dataset if dataset is not None else "wacc",
            **kwargs,
        )
    elif domain == "Tidy Finance":
        if dataset == "risk_free":
            processed_data = download_data_risk_free(
                start_date=start_date, end_date=end_date, **kwargs
            )
        elif (
            dataset is None
            or dataset in _SUPPORTED_DATASETS_HF
            or dataset.startswith("hf_")
        ):
            processed_data = download_data_huggingface(
                dataset=dataset,
                start_date=start_date,
                end_date=end_date,
                **kwargs,
            )
        else:
            supported = ", ".join(
                repr(d) for d in ("risk_free",) + _SUPPORTED_DATASETS_HF
            )
            raise ValueError(
                f"Unsupported 'Tidy Finance' dataset: '{dataset}'. "
                f"Supported datasets: {supported}. For monthly risk-free "
                "rates, use 'risk_free'; for daily rates, add "
                "frequency='daily'."
            )
    elif domain == "Pseudo Data":
        processed_data = _simulate_pseudo_data(
            dataset=dataset,
            start_date=start_date,
            end_date=end_date,
            **kwargs,
        )
    else:
        raise ValueError("Unsupported domain.")
    return processed_data
