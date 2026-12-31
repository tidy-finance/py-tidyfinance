"""Tests for download_data_baker_wurgler."""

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
from tidyfinance.download import download_data  # noqa: E402
from tidyfinance.download_open_source import (  # noqa: E402
    _read_baker_wurgler_file,
    download_data_baker_wurgler,
)

_COLUMNS = [
    "date",
    "sentiment",
    "sentiment_orth",
    "pdnd",
    "ripo",
    "nipo",
    "cefd",
    "s",
    "indpro",
    "consdur",
    "consnon",
    "consserv",
    "recess",
    "employ",
    "cpi",
]


def _sentiment_data(yearmo=("196507", "196508")):
    """The sheet 'DATA' as read: all columns as strings, with the
    capitalization of the source."""
    n = len(yearmo)
    return pl.DataFrame(
        {
            "yearmo": list(yearmo),
            "SENT": [str(-0.5 + 0.5 * i) for i in range(n)],
            "SENT_ORTH": [None] + [str(0.1 * i) for i in range(1, n)],
            "pdnd": ["1"] * n,
            "ripo": ["2"] * n,
            "nipo": ["3"] * n,
            "cefd": ["4"] * n,
            "s": ["0.1"] * n,
            "indpro": ["20"] * n,
            "consdur": ["30"] * n,
            "consnon": ["40"] * n,
            "consserv": ["50"] * n,
            "recess": ["0"] * n,
            "employ": ["60000"] * n,
            "cpi": ["31.5"] * n,
        },
        schema={
            col: pl.String
            for col in [
                "yearmo",
                "SENT",
                "SENT_ORTH",
                "pdnd",
                "ripo",
                "nipo",
                "cefd",
                "s",
                "indpro",
                "consdur",
                "consnon",
                "consserv",
                "recess",
                "employ",
                "cpi",
            ]
        },
    )


def _patch_read(data):
    if isinstance(data, Exception):
        return patch.object(tfos, "_read_baker_wurgler_file", side_effect=data)
    return patch.object(tfos, "_read_baker_wurgler_file", return_value=data)


def test_downloads_and_processes_the_monthly_sentiment_index():
    with _patch_read(_sentiment_data()):
        result = download_data_baker_wurgler()

    assert result.columns == _COLUMNS
    # Dates are aligned to the beginning of the month.
    assert result["date"].to_list() == [
        dt.date(1965, 7, 1),
        dt.date(1965, 8, 1),
    ]
    assert result["sentiment"].to_list() == [-0.5, 0.0]
    assert result["sentiment_orth"].to_list() == [None, 0.1]
    assert result["cpi"].to_list() == [31.5, 31.5]


def test_drops_rows_without_a_date():
    with _patch_read(_sentiment_data(yearmo=("196507", None))):
        result = download_data_baker_wurgler()

    assert result["date"].to_list() == [dt.date(1965, 7, 1)]


def test_filters_rows_when_both_dates_are_supplied():
    data = _sentiment_data(yearmo=("196507", "196508", "196509"))
    with _patch_read(data):
        result = download_data_baker_wurgler(
            start_date="1965-08-01", end_date="1965-08-31"
        )

    assert result["date"].to_list() == [dt.date(1965, 8, 1)]


def test_warns_when_the_requested_range_is_outside_the_available_data():
    with (
        _patch_read(_sentiment_data()),
        pytest.warns(UserWarning, match="outside the available"),
    ):
        result = download_data_baker_wurgler(
            start_date="2100-01-01", end_date="2100-12-31"
        )

    assert result.is_empty()


def test_aborts_when_the_source_layout_changes():
    with (
        _patch_read(_sentiment_data().drop("SENT_ORTH")),
        pytest.raises(ValueError, match="Missing columns.*'sent_orth'"),
    ):
        download_data_baker_wurgler()


@pytest.mark.parametrize("dataset", ["sentiment_daily", 1])
def test_aborts_on_unsupported_dataset(dataset):
    with pytest.raises(ValueError, match="'sentiment_monthly'"):
        download_data_baker_wurgler(dataset=dataset)


def test_returns_empty_dataframe_after_download_failure():
    with (
        _patch_read(ConnectionError("HTTP 404")),
        pytest.warns(UserWarning, match="due to a download or parsing failure"),
    ):
        result = download_data_baker_wurgler()

    assert result.is_empty()


def test_reads_the_data_sheet_of_the_excel_file(xlsx):
    """Read a real workbook with fastexcel; only the download is mocked."""
    workbook = xlsx(
        {
            "README": [["Investor sentiment data"]],
            "DATA": [
                [
                    "yearmo",
                    "SENT",
                    "SENT_ORTH",
                    "pdnd",
                    "ripo",
                    "nipo",
                    "cefd",
                    "s",
                    "indpro",
                    "consdur",
                    "consnon",
                    "consserv",
                    "recess",
                    "employ",
                    "cpi",
                ],
                [
                    196507,
                    -0.5,
                    None,
                    1,
                    2,
                    3,
                    4,
                    0.1,
                    20,
                    30,
                    40,
                    50,
                    0,
                    60000,
                    31.5,
                ],
                [
                    196508,
                    0,
                    0.1,
                    1,
                    2,
                    3,
                    4,
                    0.1,
                    20,
                    30,
                    40,
                    50,
                    0,
                    60000,
                    31.5,
                ],
            ],
        }
    )
    response = MagicMock(status_code=200, content=workbook)
    with patch.object(tfos.requests, "get", return_value=response) as get:
        result = download_data_baker_wurgler(
            url="https://example.com/SENTIMENT.xlsx"
        )

    assert get.call_args.args[0] == "https://example.com/SENTIMENT.xlsx"
    assert result.columns == _COLUMNS
    assert result["date"].to_list() == [
        dt.date(1965, 7, 1),
        dt.date(1965, 8, 1),
    ]
    assert result["sentiment"].to_list() == [-0.5, 0.0]
    assert result["sentiment_orth"].to_list() == [None, 0.1]
    assert result["employ"].to_list() == [60000.0, 60000.0]


def test_read_baker_wurgler_file_retries_transient_errors(xlsx):
    busy = MagicMock(status_code=503)
    ok = MagicMock(
        status_code=200, content=xlsx({"DATA": [["yearmo"], [196507]]})
    )
    with (
        patch.object(tfos.requests, "get", side_effect=[busy, ok]) as get,
        patch.object(tfos.time, "sleep"),
    ):
        result = _read_baker_wurgler_file("https://example.com/S.xlsx")

    assert get.call_count == 2
    assert result["yearmo"].to_list() == ["196507"]


def test_download_data_forwards_the_dataset():
    captured = []

    def fake(dataset, **kwargs):
        captured.append(dataset)
        return pl.DataFrame({"ok": [True]})

    with patch(
        "tidyfinance.download.download_data_baker_wurgler", side_effect=fake
    ):
        # A missing dataset defaults to 'sentiment_monthly'.
        download_data("Baker-Wurgler")

    assert captured == ["sentiment_monthly"]


if __name__ == "__main__":
    pytest.main([__file__])
