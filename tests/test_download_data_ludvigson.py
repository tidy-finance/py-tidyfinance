"""Tests for download_data_ludvigson."""

import datetime as dt
import io
import os
import sys
import zipfile
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import tidyfinance.download_open_source as tfos  # noqa: E402
from tidyfinance.download import download_data  # noqa: E402
from tidyfinance.download_open_source import (  # noqa: E402
    _find_ludvigson_zip_url,
    _read_ludvigson_files,
    download_data_ludvigson,
)

_PAGE = (
    '<p><a href="/s/MacroFinanceUncertainty_202608Update-3.zip">HERE</a>'
    '<a href="/s/generate_svfdraws_svydraws.zip">HERE</a></p>'
)

_DATES = [dt.date(1960, 7, 1), dt.date(1960, 8, 1)]


def _sheet(offset=0.0, dates=_DATES):
    """One sheet as read from the Excel file."""
    n = len(dates)
    return pl.DataFrame(
        {
            "Date": dates,
            "h=1": [round(offset + 0.1 * (i + 1), 10) for i in range(n)],
            "h=3": [round(offset + 0.1 * (i + 2), 10) for i in range(n)],
            "h=12": [round(offset + 0.1 * (i + 3), 10) for i in range(n)],
        }
    )


def _files():
    return {"Macro": _sheet(0), "Financial": _sheet(1), "Real": _sheet(2)}


def _patch_files(files=None, side_effect=None):
    return patch.object(
        tfos,
        "_read_ludvigson_files",
        return_value=files,
        side_effect=side_effect,
    )


def test_downloads_and_processes_the_uncertainty_indexes():
    with (
        patch.object(tfos, "_read_ludvigson_page", return_value=_PAGE),
        _patch_files(_files()) as read,
    ):
        result = download_data_ludvigson()

    read.assert_called_once_with(
        "https://www.sydneyludvigson.com/s/"
        "MacroFinanceUncertainty_202608Update-3.zip"
    )
    assert result.columns == ["date", "unc_macro", "unc_fin", "unc_real"]
    assert result["date"].to_list() == _DATES
    assert result["unc_macro"].to_list() == [0.1, 0.2]
    assert result["unc_fin"].to_list() == [1.1, 1.2]
    assert result["unc_real"].to_list() == [2.1, 2.2]


def test_selects_the_forecast_horizon():
    with _patch_files(_files()):
        result = download_data_ludvigson(
            horizon=12, url="https://example.com/x.zip"
        )

    assert result["unc_macro"].to_list() == [0.3, 0.4]
    assert result["unc_real"].to_list() == [2.3, 2.4]


def test_a_given_url_skips_the_website():
    with (
        patch.object(
            tfos,
            "_read_ludvigson_page",
            side_effect=AssertionError("no request expected"),
        ),
        _patch_files(_files()),
    ):
        download_data_ludvigson(url="https://example.com/x.zip")


def test_filters_rows_when_both_dates_are_supplied():
    with _patch_files(_files()):
        result = download_data_ludvigson(
            start_date="1960-08-01",
            end_date="1960-08-31",
            url="https://example.com/x.zip",
        )

    assert result["date"].to_list() == [dt.date(1960, 8, 1)]


def test_warns_when_the_requested_range_is_outside_the_available_data():
    with (
        _patch_files(_files()),
        pytest.warns(UserWarning, match="outside the available"),
    ):
        result = download_data_ludvigson(
            start_date="2100-01-01",
            end_date="2100-12-31",
            url="https://example.com/x.zip",
        )

    assert result.is_empty()


def test_drops_rows_without_a_date():
    files = _files()
    files["Macro"] = files["Macro"].with_columns(
        pl.Series("Date", [dt.date(1960, 7, 1), None])
    )
    with _patch_files(files):
        result = download_data_ludvigson(url="https://example.com/x.zip")

    # The other indexes still have the second month.
    assert result["unc_macro"].to_list() == [0.1, None]
    assert result["unc_fin"].to_list() == [1.1, 1.2]


def test_aborts_when_the_source_layout_changes():
    files = _files()
    del files["Financial"]
    with (
        _patch_files(files),
        pytest.raises(ValueError, match="unexpected layout"),
    ):
        download_data_ludvigson(url="https://example.com/x.zip")

    files = _files()
    files["Real"] = files["Real"].drop("h=1")
    with (
        _patch_files(files),
        pytest.raises(ValueError, match="unexpected layout"),
    ):
        download_data_ludvigson(url="https://example.com/x.zip")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset": "uncertainty_daily"},
        {"horizon": 6},
        {"horizon": "1"},
        {"horizon": [1, 3]},
        {"horizon": True},
    ],
)
def test_aborts_on_unsupported_arguments(kwargs):
    with pytest.raises(ValueError, match="dataset|horizon"):
        download_data_ludvigson(**kwargs)


def test_aborts_when_the_website_has_no_link_to_the_data():
    with (
        patch.object(
            tfos, "_read_ludvigson_page", return_value="<p>No data</p>"
        ),
        pytest.raises(ValueError, match="Can't find the link"),
    ):
        download_data_ludvigson()


def test_returns_empty_dataframe_after_download_failure():
    with (
        patch.object(
            tfos,
            "_read_ludvigson_page",
            side_effect=ConnectionError("HTTP 404"),
        ),
        pytest.warns(UserWarning, match="due to a download or parsing failure"),
    ):
        result = download_data_ludvigson()
    assert result.is_empty()

    with (
        _patch_files(side_effect=ConnectionError("HTTP 404")),
        pytest.warns(UserWarning, match="due to a download or parsing failure"),
    ):
        result = download_data_ludvigson(url="https://example.com/x.zip")
    assert result.is_empty()


def test_find_zip_url_resolves_relative_and_absolute_links():
    page_url = "https://example.com/uncertainty"

    assert _find_ludvigson_zip_url(_PAGE, page_url) == (
        "https://example.com/s/MacroFinanceUncertainty_202608Update-3.zip"
    )
    assert (
        _find_ludvigson_zip_url(
            '<a href="https://cdn.example.com/MacroFinanceUncertainty_1.zip">',
            page_url,
        )
        == "https://cdn.example.com/MacroFinanceUncertainty_1.zip"
    )


def test_reads_the_excel_files_in_the_zip_file(xlsx):
    """Read real workbooks in a ZIP file with fastexcel; only the
    download is mocked."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for offset, name in enumerate(["Macro", "Financial", "Real"]):
            rows = [["Date", "h=1", "h=3", "h=12"]] + [
                [date, *values]
                for date, values in zip(
                    _DATES, _sheet(offset).drop("Date").rows()
                )
            ]
            archive.writestr(
                f"data/{name}UncertaintyToCirculate.xlsx",
                xlsx({"Sheet1": rows}),
            )
        archive.writestr("data/readme.txt", "x")
    response = MagicMock(status_code=200, content=buffer.getvalue())

    with patch.object(tfos.requests, "get", return_value=response):
        files = _read_ludvigson_files("https://example.com/x.zip")
        result = download_data_ludvigson(url="https://example.com/x.zip")

    assert set(files) == {"Macro", "Financial", "Real"}
    assert result["date"].to_list() == _DATES
    assert result["unc_fin"].to_list() == [1.1, 1.2]
    assert result["unc_real"].to_list() == [2.1, 2.2]


def test_download_data_forwards_dataset_and_horizon():
    captured = []

    def fake(dataset, **kwargs):
        captured.append((dataset, kwargs.get("horizon")))
        return pl.DataFrame({"ok": [True]})

    with patch(
        "tidyfinance.download.download_data_ludvigson", side_effect=fake
    ):
        # A missing dataset defaults to 'uncertainty_monthly'.
        download_data("Ludvigson")
        download_data("Ludvigson", horizon=12)

    assert captured == [
        ("uncertainty_monthly", None),
        ("uncertainty_monthly", 12),
    ]


if __name__ == "__main__":
    pytest.main([__file__])
