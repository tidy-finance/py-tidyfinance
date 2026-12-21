"""Test script for tidyfinance package."""

import os
import sys
from unittest.mock import patch

import polars as pl
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from tidyfinance.download import download_data  # noqa: E402


def test_download_data_factors_invalid_data_set():
    with pytest.raises(ValueError, match="Unsupported domain."):
        download_data(
            domain="invalid_data_set",
            dataset="invalid",
            start_date="2020-01-01",
            end_date="2022-12-31",
        )


def test_download_data_column_ordering():
    df = download_data(
        domain="Stock Prices",
        symbols="AAPL",
        start_date="2000-01-01",
        end_date="2023-12-31",
    )
    expected_columns = [
        "symbol",
        "date",
        "volume",
        "open",
        "low",
        "high",
        "close",
        "adjusted_close",
    ]
    assert list(df.columns) == expected_columns, (
        f"Expected columns {expected_columns}, but got {list(df.columns)}"
    )


def test_download_data_requires_domain():
    """Raise when neither 'domain' nor legacy 'type' is supplied."""
    with pytest.raises(ValueError, match="'domain' is required"):
        download_data()


def test_download_data_rejects_unsupported_domain():
    """Raise an informative error for an unknown domain."""
    with pytest.raises(ValueError, match="Unsupported domain"):
        download_data(domain="not_a_domain")


def test_download_data_legacy_type_kwarg_warns():
    """Emit DeprecationWarning when 'type=' is used and translate it."""
    with patch(
        "tidyfinance.download.download_data_factors_ff",
        return_value="sentinel",
    ):
        with pytest.warns(DeprecationWarning, match="'type' is deprecated"):
            result = download_data(type="factors_ff_3_monthly")
    assert result == "sentinel"


def test_download_data_legacy_type_as_domain_warns():
    """Emit DeprecationWarning when a legacy type is passed as 'domain'."""
    with patch(
        "tidyfinance.download.download_data_factors_ff",
        return_value="sentinel",
    ):
        with pytest.warns(DeprecationWarning, match="legacy"):
            result = download_data("factors_ff_3_monthly")
    assert result == "sentinel"


def test_download_data_pseudo_dispatches_to_simulate():
    """Route domain="Pseudo Data" through _simulate_pseudo_data."""
    with pytest.warns(UserWarning, match="pseudo"):
        result = download_data(
            domain="Pseudo Data",
            dataset="crsp_monthly",
            start_date="2020-01-01",
            end_date="2020-03-31",
            n_assets=3,
        )
    assert isinstance(result, pl.DataFrame)
    assert not result.is_empty()
    assert {"permno", "date", "ret"}.issubset(result.columns)


def test_download_data_forwards_dataset_to_global_factor_data():
    """A missing 'dataset' defaults to 'factors'; explicit values pass through."""
    with patch("tidyfinance.download.download_data_jkp") as mock_jkp:
        mock_jkp.return_value = "sentinel"

        download_data(domain="Global Factor Data")
        assert mock_jkp.call_args.kwargs["dataset"] == "factors"

        download_data(domain="Global Factor Data", dataset="industry")
        assert mock_jkp.call_args.kwargs["dataset"] == "industry"


def test_download_data_forwards_dataset_to_stambaugh_yuan():
    """A missing 'dataset' defaults to 'monthly'; explicit values pass through."""
    with patch("tidyfinance.download.download_data_stambaugh_yuan") as mock_sy:
        mock_sy.return_value = "sentinel"

        download_data(domain="Stambaugh-Yuan")
        assert mock_sy.call_args.kwargs["dataset"] == "monthly"

        download_data(domain="Stambaugh-Yuan", dataset="daily")
        assert mock_sy.call_args.kwargs["dataset"] == "daily"


def test_download_data_dispatches_pastor_stambaugh():
    """domain='Pastor-Stambaugh' routes to download_data_pastor_stambaugh."""
    with patch(
        "tidyfinance.download.download_data_pastor_stambaugh",
        return_value="sentinel",
    ) as mock_ps:
        result = download_data(
            domain="Pastor-Stambaugh",
            start_date="2020-01-01",
            end_date="2020-12-31",
        )
    assert result == "sentinel"
    mock_ps.assert_called_once_with(
        start_date="2020-01-01", end_date="2020-12-31"
    )


def test_download_data_legacy_domain_alias_warns():
    """Emit DeprecationWarning when a legacy machine-readable domain is used."""
    with patch(
        "tidyfinance.download.download_data_factors_ff",
        return_value="sentinel",
    ):
        with pytest.warns(DeprecationWarning, match="is deprecated"):
            result = download_data(
                domain="famafrench",
                dataset="Fama/French 3 Factors",
            )
    assert result == "sentinel"


def test_unknown_tidy_finance_dataset_lists_risk_free():
    """An unknown 'Tidy Finance' dataset names all datasets of the
    domain, including 'risk_free', and how to get daily rates."""
    with pytest.raises(ValueError) as err:
        download_data("Tidy Finance", "risk_free_monthly")
    message = str(err.value)
    assert "Unsupported 'Tidy Finance' dataset: 'risk_free_monthly'" in message
    assert "'risk_free'" in message
    assert "'factor_library'" in message
    assert "frequency='daily'" in message


def test_download_data_forwards_the_dataset_to_epu():
    captured = []

    def fake(dataset, **kwargs):
        captured.append(dataset)
        return pl.DataFrame({"ok": [True]})

    with patch("tidyfinance.download.download_data_epu", side_effect=fake):
        # A missing dataset defaults to 'epu_monthly'.
        download_data("Economic Policy Uncertainty")
        download_data(
            "Economic Policy Uncertainty", "epu_three_component_monthly"
        )

    assert captured == ["epu_monthly", "epu_three_component_monthly"]


if __name__ == "__main__":
    # Run all tests
    pytest.main([__file__])
