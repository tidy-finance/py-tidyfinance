"""Tests for download_data_constituents."""

import os
import sys
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from tidyfinance.download import download_data
from tidyfinance.download_open_source import download_data_constituents  # noqa: E402


def _supported_indexes_df(index="DAX"):
    return pl.DataFrame({"index": [index], "url": ["url"], "skip": [0]})


def test_unsupported_indexes_fail():
    """Test unsupported indexes fail."""
    with patch(
        "tidyfinance.download_open_source.list_supported_indexes",
        return_value=_supported_indexes_df(),
    ):
        with pytest.raises(ValueError, match="not supported"):
            download_data_constituents("UNKNOWN")


def test_download_errors_can_return_none():
    """Test download errors can return None."""
    response_mock = MagicMock()
    response_mock.status_code = 500
    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df(),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            side_effect=Exception("network error"),
        ),
    ):
        with pytest.raises(Exception):
            download_data_constituents("DAX")


def test_non_200_responses_fail():
    """Test non-200 responses fail."""
    response_mock = MagicMock()
    response_mock.status_code = 500
    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df(),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ),
    ):
        with pytest.raises(ValueError, match="Failed to download data"):
            download_data_constituents("DAX")


def test_german_csv_layout_is_parsed_and_cleaned():
    """Test German CSV layout is parsed and cleaned."""
    csv = "\n".join(
        [
            "Anlageklasse,Emittententicker,Name,Standort,Börse",
            "Aktien, ABC ,Alpha AG,Germany,Xetra",
            "Aktien,-,Bad AG,Germany,Xetra",
            "Bonds,BND,Bond AG,Germany,Xetra",
            "Aktien,CASH,CASH,Germany,Xetra",
            "Aktien,DAX,DAX INDEX,Germany,Xetra",
        ]
    )
    response_mock = MagicMock()
    response_mock.status_code = 200
    response_mock.text = csv

    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df("DAX"),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ),
    ):
        out = download_data_constituents("DAX")

    assert isinstance(out, pl.DataFrame)
    assert list(out["symbol"]) == ["ABC.DE"]
    assert list(out["name"]) == ["Alpha AG"]


def test_asset_class_layout_covers_exchanges_and_symbol_rules():
    """Test Asset Class layout covers exchanges and symbol rules."""
    exchanges = [
        "Deutsche Boerse AG",
        "Boerse Berlin",
        "Borsa Italiana",
        "Nyse Euronext - Euronext Paris",
        "Euronext Amsterdam",
        "Nasdaq Omx Helsinki Ltd.",
        "Singapore Exchange",
        "Asx - All Markets",
        "London Stock Exchange",
        "SIX Swiss Exchange",
        "Tel Aviv Stock Exchange",
        "Tokyo Stock Exchange",
        "Hong Kong Stock Exchange",
        "Toronto Stock Exchange",
        "Euronext Brussels",
        "Euronext Lisbon",
        "Bovespa",
        "Mexican Stock Exchange",
        "Stockholm Stock Exchange",
        "Oslo Stock Exchange",
        "Johannesburg Stock Exchange",
        "Korea Exchange",
        "Shanghai Stock Exchange",
        "Shenzhen Stock Exchange",
        "Other Exchange",
    ]
    rows = [
        f"Equity,SYM{i + 1},Company {i + 1},Loc,{ex}"
        for i, ex in enumerate(exchanges)
    ]
    rows[0] = f"Equity,BAD SYM/PR..,NATIONAL BANK OF CANADA,Loc,{exchanges[0]}"

    csv = "\n".join(
        ["Asset Class,Ticker,Name,Location,Exchange"]
        + rows
        + [
            "Cash,IGN,Ignored,Loc,Other Exchange",
            "Equity,USD,Bad,Loc,Other Exchange",
            "Equity,IDX,MSCI WORLD,Loc,Other Exchange",
        ]
    )

    response_mock = MagicMock()
    response_mock.status_code = 200
    response_mock.text = csv

    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df("MSCI World"),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ),
    ):
        out = download_data_constituents("MSCI World")

    assert isinstance(out, pl.DataFrame)
    # 25 exchange rows survive; symbol uniqueness mirrors R assertions
    assert len(out) == len(exchanges)
    symbols = set(out["symbol"].to_list())
    for expected in [
        "SYM2.BE",
        "SYM3.MI",
        "SYM4.PA",
        "SYM5.AS",
        "SYM6.HE",
        "SYM7.SI",
        "SYM8.AX",
        "SYM9.L",
        "SYM10.SW",
        "SYM11.TA",
        "SYM12.T",
        "SYM13.HK",
        "SYM14.TO",
        "SYM15.BR",
        "SYM16.LS",
        "SYM17.SA",
        "SYM18.MX",
        "SYM19.ST",
        "SYM20.OL",
        "SYM21.J",
        "SYM22.KS",
        "SYM23.SS",
        "SYM24.SZ",
        "SYM25",
    ]:
        assert expected in symbols


def test_download_request_pipeline_is_executed():
    """Test download request pipeline is executed."""
    csv = (
        "Asset Class,Ticker,Name,Location,Exchange\n"
        "Equity,AAPL,Apple Inc,United States,Nasdaq"
    )
    response_mock = MagicMock()
    response_mock.status_code = 200
    response_mock.text = csv

    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=pl.DataFrame(
                {"index": ["S&P 500"], "url": ["mock-url"], "skip": [0]}
            ),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="test-agent",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ) as mock_get,
    ):
        out = download_data_constituents("S&P 500")

    assert "AAPL" in out["symbol"].to_list()
    mock_get.assert_called()


def test_header_row_is_detected_after_preamble():
    """Test the header row is found without a fixed skip count."""
    csv = "\n".join(
        [
            "Fondspositionen per,30.09.2026",
            "",
            "Anlageklasse,Emittententicker,Name,Standort,Börse",
            "Aktien,ABC,Alpha AG,Germany,Xetra",
        ]
    )
    response_mock = MagicMock()
    response_mock.status_code = 200
    response_mock.text = csv

    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df("DAX"),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ),
    ):
        out = download_data_constituents("DAX")

    assert out["symbol"].to_list() == ["ABC.DE"]


def test_path_reads_ishares_file_without_network(tmp_path):
    """Test 'path' reads a local iShares file and makes no request."""
    file = tmp_path / "holdings.csv"
    file.write_text(
        "Preamble\n"
        "Anlageklasse,Emittententicker,Name,Standort,Börse\n"
        "Aktien,ABC,Alpha AG,Germany,Xetra\n"
        "Aktien,DAX,DAX INDEX,Germany,Xetra\n",
        encoding="utf-8",
    )
    with patch("tidyfinance.download_open_source.requests.get") as mock_get:
        out = download_data_constituents(index="DAX", path=file)

    mock_get.assert_not_called()
    assert out["symbol"].to_list() == ["ABC.DE"]
    assert out.columns == ["symbol", "name", "location", "exchange", "currency"]


def test_path_without_index_skips_index_name_filter(tmp_path):
    """Test 'path' works without 'index' and keeps index-named rows."""
    file = tmp_path / "holdings.csv"
    file.write_text(
        "Anlageklasse,Emittententicker,Name,Standort,Börse\n"
        "Aktien,ABC,Alpha AG,Germany,Xetra\n"
        "Aktien,DAX,DAX INDEX,Germany,Xetra\n",
        encoding="utf-8",
    )
    out = download_data_constituents(path=file)

    assert out["symbol"].to_list() == ["ABC.DE", "DAX.DE"]


def test_path_reads_latin1_file(tmp_path):
    """Test a Latin-1 encoded holdings file is decoded."""
    file = tmp_path / "holdings.csv"
    file.write_bytes(
        (
            "Anlageklasse,Emittententicker,Name,Standort,Börse\n"
            "Aktien,ABC,Alpha AG,Germany,Xetra\n"
        ).encode("latin-1")
    )
    out = download_data_constituents(path=file)

    assert out["symbol"].to_list() == ["ABC.DE"]


def test_path_reads_utf8_file_with_byte_order_mark(tmp_path):
    """Test a UTF-8 holdings file with a byte order mark is decoded."""
    file = tmp_path / "holdings.csv"
    file.write_bytes(
        b"\xef\xbb\xbf"
        + (
            "Anlageklasse,Emittententicker,Name,Standort,Börse\n"
            "Aktien,ABC,Alpha AG,Germany,Xetra\n"
        ).encode()
    )
    out = download_data_constituents(path=file)

    assert out["symbol"].to_list() == ["ABC.DE"]


def test_download_data_passes_path_to_the_constituents_reader(tmp_path):
    """Test download_data forwards 'path' to the constituents reader."""
    file = tmp_path / "holdings.csv"
    file.write_text(
        "Asset Class,Ticker,Name,Location,Exchange\n"
        "Equity,AAPL,Apple Inc,United States,Nasdaq\n"
    )
    out = download_data("Index Constituents", path=file)

    assert out["symbol"].to_list() == ["AAPL"]


def test_unknown_file_layout_fails(tmp_path):
    """Test a file without an iShares header row fails."""
    file = tmp_path / "other.csv"
    file.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(ValueError, match="Unknown column format"):
        download_data_constituents(path=file)


def test_index_or_path_is_required():
    """Test calling without 'index' and 'path' fails."""
    with pytest.raises(ValueError, match="'index'.*'path'"):
        download_data_constituents()


def test_failed_download_points_to_path_fallback():
    """Test the download error message mentions the 'path' fallback."""
    response_mock = MagicMock()
    response_mock.status_code = 404
    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df(),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ),
    ):
        with pytest.raises(ValueError, match="path="):
            download_data_constituents("DAX")


if __name__ == "__main__":
    # Run all tests
    pytest.main([__file__])


_WEB_PAGE = (
    "<!doctype html>\n<html><head><title>iShares</title></head>\n"
    "<body>Asset Class</body></html>"
)


def test_web_page_instead_of_csv_fails_clearly():
    """A web page instead of the holdings CSV raises a clear error."""
    response_mock = MagicMock()
    response_mock.status_code = 200
    response_mock.text = _WEB_PAGE
    with (
        patch(
            "tidyfinance.download_open_source.list_supported_indexes",
            return_value=_supported_indexes_df("DAX"),
        ),
        patch(
            "tidyfinance.download_open_source._get_random_user_agent",
            return_value="ua",
        ),
        patch(
            "tidyfinance.download_open_source.requests.get",
            return_value=response_mock,
        ),
    ):
        with pytest.raises(ValueError, match="web page instead"):
            download_data_constituents(index="DAX")


def test_web_page_in_path_fails_clearly(tmp_path):
    """A saved web page passed via path raises a clear error."""
    file = tmp_path / "holdings.csv"
    file.write_text(_WEB_PAGE, encoding="utf-8")
    with pytest.raises(ValueError, match="is a web page"):
        download_data_constituents(path=file)


def test_swaps_and_warrants_in_us_files_are_dropped(tmp_path):
    """Swaps and warrants in iShares' US holdings files are dropped."""
    csv = "\n".join(
        [
            "Ticker,Name,Type,Sector,Asset Class,Market Value,Location,"
            "Exchange",
            "ABC,ALPHA INC,EQUITY,Sector,Equity,1,United States,NYSE",
            "ABC,ALPHA INC,SWAP,Sector,Equity,0,United States,NYSE",
            "XYZ,OMEGA WARRANT,WARRANT,Sector,Equity,0,United States,"
            "NASDAQ",
        ]
    )
    file = tmp_path / "holdings.csv"
    file.write_text(csv, encoding="utf-8")

    out = download_data_constituents(path=file)

    assert out["symbol"].to_list() == ["ABC"]


def test_us_file_exchange_names_get_suffixes_and_currencies(tmp_path):
    """Exchange names of iShares' US holdings files are mapped."""
    exchanges = [
        "Hong Kong Exchanges And Clearing Ltd",
        "Korea Exchange (Stock Market)",
        "Nyse Euronext - Euronext Brussels",
        "Nyse Euronext - Euronext Lisbon",
        "Oslo Bors Asa",
        "Deutsche Boerse Xetra",
        "Bolsa Mexicana De Valores",
        "XBSP",
        "NYSE",
    ]
    rows = [
        f"SYM{i},Company {i},EQUITY,Sector,Equity,1,Loc,{exchange}"
        for i, exchange in enumerate(exchanges, start=1)
    ]
    file = tmp_path / "holdings.csv"
    file.write_text(
        "\n".join(
            [
                "Ticker,Name,Type,Sector,Asset Class,Market Value,"
                "Location,Exchange",
                *rows,
            ]
        ),
        encoding="utf-8",
    )

    out = download_data_constituents(path=file)

    assert out["symbol"].to_list() == [
        "SYM1.HK",
        "SYM2.KS",
        "SYM3.BR",
        "SYM4.LS",
        "SYM5.OL",
        "SYM6.DE",
        "SYM7.MX",
        "SYM8.SA",
        "SYM9",
    ]
    assert out["currency"].to_list() == [
        "HKD",
        "KRW",
        "EUR",
        "EUR",
        "NOK",
        "EUR",
        "MXN",
        "BRL",
        "USD",
    ]


def test_us_indexes_point_to_latest_holdings_files():
    """US indexes read the latest-holdings.csv of iShares' US funds."""
    from tidyfinance.utilities import list_supported_indexes

    us = [
        "S&P 500",
        "S&P 100",
        "Russell 1000",
        "Russell 2000",
        "Russell 3000",
        "S&P SmallCap 600",
        "MSCI World",
        "MSCI Emerging Markets",
        "MSCI ACWI",
    ]
    urls = list_supported_indexes().filter(pl.col("index").is_in(us))
    assert urls.height == len(us)
    assert all(
        url.startswith("https://www.ishares.com/us/products/")
        and url.endswith("/latest-holdings.csv")
        for url in urls["url"]
    )
