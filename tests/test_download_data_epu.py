"""Tests for download_data_epu."""

import datetime as dt
import os
import sys
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import tidyfinance.download_open_source as tfos  # noqa: E402
from tidyfinance.download_open_source import (  # noqa: E402
    _read_epu_file,
    download_data_epu,
)


def _epu_news():
    """The news-based sheet as read: all columns as strings, newest month
    first, followed by the source note."""
    return pl.DataFrame(
        {
            "Year": [
                "1985",
                "1900",
                "Source: 'Measuring Economic Policy Uncertainty'",
            ],
            "Month": ["2", "1", None],
            "News_Based_Policy_Uncert_Index": ["78.3", "140.1", None],
        }
    )


def _epu_three_component():
    return pl.DataFrame(
        {
            "Year": ["1985", "1985", "Source"],
            "Month": ["1.0", "2.0", None],
            "Three_Component_Index": ["125", "99", None],
            "News_Based_Policy_Uncert_Index": ["104", "78.3", None],
            "FedStateLocal_Ex_disagreement": ["1", "2", None],
            "CPI_disagreement": ["3", "4", None],
            "Tax_expiration": ["5", "6", None],
        }
    )


def _patch_read(data):
    sheets = []

    def read(url, sheet):
        sheets.append(sheet)
        if isinstance(data, Exception):
            raise data
        return data

    return patch.object(tfos, "_read_epu_file", side_effect=read), sheets


def test_downloads_and_processes_the_news_based_index():
    patcher, sheets = _patch_read(_epu_news())
    with patcher:
        result = download_data_epu()

    assert sheets == ["Main News Index"]
    assert result.columns == ["date", "epu"]
    # The source note is dropped and the data is sorted by date.
    assert result["date"].to_list() == [
        dt.date(1900, 1, 1),
        dt.date(1985, 2, 1),
    ]
    assert result["epu"].to_list() == [140.1, 78.3]


def test_downloads_and_processes_the_three_component_index():
    patcher, sheets = _patch_read(_epu_three_component())
    with patcher:
        result = download_data_epu("epu_three_component_monthly")

    assert sheets == ["Legacy Three Component EPU"]
    assert result.columns == [
        "date",
        "epu",
        "epu_news",
        "fed_state_local_exp_disagreement",
        "cpi_disagreement",
        "tax_expiration",
    ]
    assert result["date"].to_list() == [
        dt.date(1985, 1, 1),
        dt.date(1985, 2, 1),
    ]
    assert result["epu"].to_list() == [125.0, 99.0]
    assert result["tax_expiration"].to_list() == [5.0, 6.0]


def test_filters_rows_when_both_dates_are_supplied():
    patcher, _ = _patch_read(_epu_news())
    with patcher:
        result = download_data_epu(
            start_date="1985-01-01", end_date="1985-12-31"
        )

    assert result["date"].to_list() == [dt.date(1985, 2, 1)]


def test_warns_when_the_requested_range_is_outside_the_available_data():
    patcher, _ = _patch_read(_epu_news())
    with patcher, pytest.warns(UserWarning, match="outside the available"):
        result = download_data_epu(
            start_date="2100-01-01", end_date="2100-12-31"
        )

    assert result.is_empty()


def test_aborts_when_the_source_layout_changes():
    patcher, _ = _patch_read(
        _epu_news().drop("News_Based_Policy_Uncert_Index")
    )
    with patcher, pytest.raises(ValueError, match="Missing columns"):
        download_data_epu()


@pytest.mark.parametrize("dataset", ["epu_daily", ["epu_monthly"], 1])
def test_aborts_on_unsupported_dataset(dataset):
    with pytest.raises(ValueError, match="'dataset' must be one of"):
        download_data_epu(dataset=dataset)


def test_returns_empty_dataframe_after_download_failure():
    patcher, _ = _patch_read(ConnectionError("HTTP 404"))
    with (
        patcher,
        pytest.warns(UserWarning, match="due to a download or parsing failure"),
    ):
        result = download_data_epu()

    assert isinstance(result, pl.DataFrame)
    assert result.is_empty()


def _epu_workbook(xlsx):
    """The EPU workbook with numeric cells and a source note per sheet."""
    return xlsx(
        {
            "Main News Index": [
                ["Year", "Month", "News_Based_Policy_Uncert_Index"],
                [1985, 2, 78.3],
                [1900, 1, 140.1],
                ["Source: 'Measuring Economic Policy Uncertainty'"],
            ],
            "Legacy Three Component EPU": [
                [
                    "Year",
                    "Month",
                    "Three_Component_Index",
                    "News_Based_Policy_Uncert_Index",
                    "FedStateLocal_Ex_disagreement",
                    "CPI_disagreement",
                    "Tax_expiration",
                ],
                [1985, 1, 125, 104, 1, 3, 5],
                [1985, 2, 99, 78.3, 2, 4, 6],
                ["Source"],
            ],
        }
    )


def test_reads_both_sheets_of_the_excel_file(xlsx):
    """Read a real workbook with fastexcel; only the download is mocked."""
    response = MagicMock(status_code=200, content=_epu_workbook(xlsx))
    with patch.object(tfos.requests, "get", return_value=response) as get:
        news = download_data_epu(url="https://example.com/EPU.xlsx")
        legacy = download_data_epu("epu_three_component_monthly")

    assert get.call_args_list[0].args[0] == "https://example.com/EPU.xlsx"
    assert news["date"].to_list() == [
        dt.date(1900, 1, 1),
        dt.date(1985, 2, 1),
    ]
    assert news["epu"].to_list() == [140.1, 78.3]
    assert legacy.columns[1:3] == ["epu", "epu_news"]
    assert legacy["epu"].to_list() == [125.0, 99.0]
    assert legacy["tax_expiration"].to_list() == [5.0, 6.0]


def test_read_epu_file_retries_transient_errors(xlsx):
    busy = MagicMock(status_code=503)
    ok = MagicMock(status_code=200, content=_epu_workbook(xlsx))
    with (
        patch.object(tfos.requests, "get", side_effect=[busy, ok]) as get,
        patch.object(tfos.time, "sleep"),
    ):
        result = _read_epu_file(
            "https://example.com/EPU.xlsx", "Main News Index"
        )

    assert get.call_count == 2
    assert result.columns == [
        "Year",
        "Month",
        "News_Based_Policy_Uncert_Index",
    ]


if __name__ == "__main__":
    pytest.main([__file__])
