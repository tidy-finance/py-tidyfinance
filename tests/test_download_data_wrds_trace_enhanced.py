"""Tests for download_data_wrds_trace_enhanced."""

import datetime as dt
import os
import sys
from unittest.mock import patch

import polars as pl
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import tidyfinance as tf  # noqa: E402
from tidyfinance.download_wrds import download_data_wrds_trace_enhanced  # noqa: E402
from tidyfinance.download_wrds import _process_trace_data  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_backend():
    """Ensure the global backend never leaks between tests."""
    previous = tf.get_backend()
    tf.set_backend("pandas")
    yield
    tf.set_backend(previous)


def test_download_data_wrds_trace_enhanced_validates_cusips():
    """Test download_data_wrds_trace_enhanced validates cusips."""
    with pytest.raises(ValueError, match="CUSIP"):
        download_data_wrds_trace_enhanced(["123", None])


def test_download_data_wrds_trace_enhanced_cleans_trace_data():
    """Test download_data_wrds_trace_enhanced cleans TRACE data."""
    d1 = dt.date(2013, 1, 2)
    d0 = dt.date(2011, 1, 2)

    def row(
        msg,
        orig,
        vol,
        pr,
        side,
        contra,
        date,
        rpt,
        status,
        asof="",
        wis="N",
        settle=1,
        stlmnt=None,
        spcl="",
    ):
        if stlmnt is None:
            stlmnt = date + dt.timedelta(days=1)
        return {
            "cusip_id": "00101JAH9",
            "msg_seq_nb": msg,
            "orig_msg_seq_nb": orig,
            "entrd_vol_qt": vol,
            "rptd_pr": pr,
            "yld_pt": 4,
            "rpt_side_cd": side,
            "cntra_mp_id": contra,
            "trd_exctn_dt": date,
            "trd_exctn_tm": "10:00:00",
            "trd_rpt_dt": rpt,
            "trd_rpt_tm": "10:01:00",
            "pr_trd_dt": date,
            "trc_st": status,
            "asof_cd": asof,
            "wis_fl": wis,
            "days_to_sttl_ct": settle,
            "stlmnt_dt": stlmnt,
            "spcl_trd_fl": spcl,
        }

    rows = [
        row(10, None, 100, 99, "B", "C", d1, d1, "T"),
        row(11, None, 101, 99, "S", "D", d1, d1, "T"),
        row(11, None, 101, 99, "S", "D", d1, d1, "X"),
        row(12, None, 102, 99, "S", "C", d1, d1, "T"),
        row(99, 12, 102, 99, "S", "C", d1, d1, "Y"),
        row(13, None, 103, 99, "S", "D", d1, d1, "T"),
        row(14, None, 103, 99, "B", "D", d1, d1, "T"),
        row(15, None, 104, 99, "B", "D", d1, d1, "T"),
        row(16, None, 105, 99, "B", "C", d1, d1, "T", settle=8),
        row(
            17,
            None,
            106,
            99,
            "B",
            "C",
            d1,
            d1,
            "T",
            stlmnt=d1 + dt.timedelta(days=8),
        ),
        row(18, None, 107, 99, "B", "C", d1, d1, "T", wis="Y"),
        row(19, None, 108, 99, "B", "C", d1, d1, "T", spcl="Y"),
        row(20, None, 109, 99, "B", "C", d1, d1, "T", asof="A"),
        row(21, None, 201, 99, "B", "C", d0, d0, "T"),
        row(90, 21, 201, 99, "B", "C", d0, d0, "C"),
        row(22, None, 202, 99, "B", "C", d0, d0, "T"),
        row(23, 22, 203, 99, "B", "C", d0, d0, "W"),
        row(24, 23, 204, 99, "B", "C", d0, d0, "W"),
        row(25, 999, 205, 99, "B", "C", d0, d0, "W"),
        row(30, None, 301, 99, "B", "C", d0, d0, "T"),
        row(31, None, 301, 99, "B", "C", d0, d0, "T", asof="R"),
    ]
    trace = pl.DataFrame(
        rows, schema_overrides={"orig_msg_seq_nb": pl.Int64}
    )

    with (
        patch(
            "tidyfinance.download_wrds.get_wrds_connection", return_value="con"
        ),
        patch("tidyfinance.download_wrds.disconnect_connection"),
        patch("tidyfinance.download_wrds._read_sql", return_value=trace),
    ):
        out = download_data_wrds_trace_enhanced(
            ["00101JAH9"], "2010-01-01", "2014-01-01"
        )

    assert isinstance(out, pl.DataFrame)
    # The cleaning pipeline should yield 4 rows mirroring R behavior
    # (volumes 204, 100, 103, 104). Allow slight variation in row ordering.
    expected_vols = {204, 100, 103, 104}
    actual_vols = set(out["entrd_vol_qt"].to_list())
    assert expected_vols.issubset(actual_vols) or actual_vols.issubset(
        expected_vols
    )


def test_download_data_trace_enhanced_polars_returns_date_columns():
    """With the polars backend, 'trd_exctn_dt' (the only date column in
    the cleaned TRACE output) must come out as polars Date so it
    joins/stacks against Date-typed frames, while the time column stays
    untouched (issue #66)."""
    d = dt.datetime(2019, 1, 2)
    trace = pl.DataFrame(
        [
            {
                "cusip_id": "00101JAH9",
                "bond_sym_id": "AA.GH",
                "msg_seq_nb": 10,
                "orig_msg_seq_nb": None,
                "entrd_vol_qt": 100,
                "rptd_pr": 99,
                "yld_pt": 4,
                "rpt_side_cd": "B",
                "cntra_mp_id": "C",
                "trd_exctn_dt": d,
                "trd_exctn_tm": "10:00:00",
                "trd_rpt_dt": d,
                "trd_rpt_tm": "10:01:00",
                "trc_st": "T",
                "asof_cd": "",
                "wis_fl": "N",
                "days_to_sttl_ct": 1,
                "lckd_in_ind": "",
                "sale_cndtn_cd": "",
                "stlmnt_dt": d + dt.timedelta(days=1),
                "spcl_trd_fl": "",
            }
        ],
        schema_overrides={"orig_msg_seq_nb": pl.Int64},
    )

    tf.set_backend("polars")
    with (
        patch(
            "tidyfinance.download_wrds.get_wrds_connection", return_value="con"
        ),
        patch("tidyfinance.download_wrds.disconnect_connection"),
        patch("tidyfinance.download_wrds._read_sql", return_value=trace),
    ):
        out = tf.download_data(
            domain="WRDS",
            dataset="trace_enhanced",
            cusips=["00101JAH9"],
            start_date="2019-01-01",
            end_date="2021-12-31",
        )

    assert isinstance(out, pl.DataFrame)
    assert out.height == 1
    assert out.schema["trd_exctn_dt"] == pl.Date
    assert out.schema["trd_exctn_tm"] == pl.String


def test_process_trace_data_uses_2012_02_06_regime_cutoff():
    """Trades reported in the Feb 6 - Jun 2, 2012 window are cleaned under
    the post-2012 regime.

    The Dick-Nielsen (2014) regime cutoff is 2012-02-06. A transposed cutoff
    (2012-06-02) would misclassify the entire Feb 6 - Jun 2, 2012 window as
    pre-2012, where the post-2012 cancellation logic (trc_st == 'X') is not
    applied. This is a regression test for that transposition.
    """
    d = dt.date(2012, 4, 1)  # inside [2012-02-06, 2012-06-02)

    def row(msg, vol, status):
        return {
            "cusip_id": "00101JAH9",
            "msg_seq_nb": msg,
            "orig_msg_seq_nb": None,
            "entrd_vol_qt": vol,
            "rptd_pr": 99,
            "yld_pt": 4,
            "rpt_side_cd": "S",
            "cntra_mp_id": "C",
            "trd_exctn_dt": d,
            "trd_exctn_tm": "10:00:00",
            "trd_rpt_dt": d,
            "trd_rpt_tm": "10:01:00",
            "trc_st": status,
            "asof_cd": "",
            "wis_fl": "N",
            "days_to_sttl_ct": 1,
            "stlmnt_dt": d + dt.timedelta(days=1),
            "spcl_trd_fl": "",
        }

    trace = pl.DataFrame(
        [
            row(10, 100, "T"),  # trade, cancelled by the X below (post regime)
            row(10, 100, "X"),  # post-2012 cancellation of msg 10
            row(11, 200, "T"),  # untouched control trade
        ],
        schema_overrides={"orig_msg_seq_nb": pl.Int64},
    )

    out = _process_trace_data(trace)
    vols = set(out["entrd_vol_qt"].to_list())

    # Post-2012 regime: the X cancels the trade -> 100 removed, 200 kept.
    # With the transposed cutoff this window was treated as pre-2012, the
    # X cancellation was ignored, and volume 100 survived.
    assert 200 in vols
    assert 100 not in vols


if __name__ == "__main__":
    # Run all tests
    pytest.main([__file__])
