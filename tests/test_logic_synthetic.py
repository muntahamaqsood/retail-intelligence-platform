r"""Tests for project logic that run without the retail workbook or warehouse.

Run from the project root:
    .\.venv\Scripts\python.exe -m pytest tests/test_logic_synthetic.py -v

These tests use small sample datasets to check that lag and rolling features use
earlier weeks, invoice rules behave as expected, cancellations are matched
one-to-one within the time window, and walk-forward training uses earlier
weeks only.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_warehouse as bw              # noqa: E402
import evaluate_forecasting as ef         # noqa: E402
import prepare_forecasting as pf          # noqa: E402


# ---------- forecasting features: past-only ----------

def weekly_frame(n=70):
    weeks = pd.date_range("2010-01-04", periods=n, freq="7D")
    iso = weeks.isocalendar().week.astype(int).to_numpy()
    return pd.DataFrame({
        "week_start": weeks,
        "units": np.arange(1, n + 1) * 100.0,
        "is_missing_week": False,
        "is_partial_last_week": False,
        "iso_week": iso,
        "month": weeks.month,
        "week_sin": np.sin(2 * np.pi * iso / 52),
        "week_cos": np.cos(2 * np.pi * iso / 52),
        "n_bank_holidays": 0,
        "expected_trading_days": 5,
    })


def test_lag_features_come_only_from_earlier_weeks():
    out = pf.build_features(weekly_frame(), "units").set_index("week_start")
    week = pd.Timestamp("2010-06-14")
    target = out.loc[week, "target"]
    assert out.loc[week, "lag_1"] == target - 100
    assert out.loc[week, "lag_2"] == target - 200
    assert out.loc[week, "roll_mean_4"] == pytest.approx(target - 250)   # mean of the 4 earlier weeks


def test_changing_a_later_week_never_changes_earlier_features():
    base = weekly_frame()
    changed = base.copy()
    changed.loc[changed.index[-1], "units"] = 999_999.0
    a = pf.build_features(base, "units")
    b = pf.build_features(changed, "units")
    features = ["lag_1", "lag_2", "roll_mean_4", "lag_52"]
    pd.testing.assert_frame_equal(a.iloc[:-1][features], b.iloc[:-1][features])


def test_missing_and_partial_weeks_are_dropped():
    frame = weekly_frame()
    frame.loc[10, "is_missing_week"] = True
    frame.loc[frame.index[-1], "is_partial_last_week"] = True
    out = pf.build_features(frame, "units")
    assert frame.loc[10, "week_start"] not in set(out["week_start"])
    assert frame.loc[frame.index[-1], "week_start"] not in set(out["week_start"])


# ---------- extreme invoices ----------

def test_extreme_invoice_needs_both_share_and_size():
    inv = pd.DataFrame({
        "invoice_no": ["big", "small_share", "tiny", "rest"],
        "week_start": pd.to_datetime(["2010-03-01"] * 4),
        "units": [12_000, 11_000, 900, 60_000],   # shares: 14%, 13%, ~1%, 71%
    })
    flagged = pf.flag_extreme(inv).set_index("invoice_no")["is_extreme"]
    assert flagged["rest"]                       # >= 25% of the week AND >= 10,000 units
    assert not flagged["big"]                    # >= 10,000 units but under 25% of the week
    assert not flagged["tiny"]                   # small and small share


def test_a_large_share_of_a_tiny_week_is_not_extreme():
    inv = pd.DataFrame({"invoice_no": ["a", "b"],
                        "week_start": pd.to_datetime(["2010-03-01"] * 2),
                        "units": [900, 100]})    # 90% of the week but under 10,000 units
    assert not pf.flag_extreme(inv)["is_extreme"].any()


# ---------- administrative stock codes ----------

@pytest.mark.parametrize("code,expected", [
    ("POST", True), ("gift_0001_20", True), ("TEST001", True),
    ("85123A", False), ("22423", False), (None, False), (float("nan"), False),
])
def test_admin_code_rule(code, expected):
    assert bw.admin_code(code) is expected


# ---------- cancellation matching ----------

def stg(rows):
    cols = ["line_id", "invoice_no", "customer_id", "stock_code", "unit_price", "quantity",
            "invoice_ts", "is_valid_sale", "is_cancellation", "is_admin_code"]
    frame = pd.DataFrame(rows, columns=cols)
    frame["invoice_ts"] = pd.to_datetime(frame["invoice_ts"])
    con = duckdb.connect()
    con.register("frame", frame)
    con.execute("CREATE TABLE stg_transactions AS SELECT * FROM frame")
    return con


def order(line, inv, ts, qty=5):
    return (line, inv, 1, "A1", 2.5, qty, ts, True, False, False)


def cancel(line, inv, ts, qty=-5):
    return (line, inv, 1, "A1", 2.5, qty, ts, False, True, False)


def matched(con):
    return con.execute("SELECT order_line_id, cancel_line_id FROM matched_pairs").fetchall()


def test_cancellation_inside_the_window_is_matched():
    con = stg([order(1, "10", "2010-03-01 10:00"), cancel(2, "C11", "2010-03-01 12:00")])
    bw.match_pairs(con)
    assert matched(con) == [(1, 2)]


def test_cancellation_after_the_window_is_not_matched():
    con = stg([order(1, "10", "2010-03-01 10:00"), cancel(2, "C11", "2010-03-03 10:00")])
    bw.match_pairs(con)
    assert matched(con) == []


def test_matching_is_one_to_one():
    con = stg([order(1, "10", "2010-03-01 10:00"),
               cancel(2, "C11", "2010-03-01 11:00"),
               cancel(3, "C12", "2010-03-01 12:00")])
    bw.match_pairs(con)
    assert len(matched(con)) == 1               # one order cannot cancel twice


def test_a_different_quantity_is_not_matched():
    con = stg([order(1, "10", "2010-03-01 10:00", qty=5),
               cancel(2, "C11", "2010-03-01 11:00", qty=-4)])
    bw.match_pairs(con)
    assert matched(con) == []


# ---------- metrics and walk-forward ----------

def test_error_metrics_on_known_values():
    y, p = np.array([10.0, 20.0]), np.array([12.0, 18.0])
    assert ef.mae(y, p) == 2.0
    assert ef.rmse(y, p) == 2.0
    assert ef.smape(y, y) == 0.0
    assert ef.smape(np.array([0.0]), np.array([0.0])) == 0.0   # no division by zero


def test_walk_forward_trains_only_on_earlier_weeks(monkeypatch):
    ml = pf.build_features(weekly_frame(70), "units")
    ml["lag_52"] = ml["lag_52"].astype(float)
    monkeypatch.setattr(ef, "TEST_START", ml["week_start"].iloc[-4])
    result = ef.walk_forward(ml)
    assert len(result) == 4
    for _, row in result.iterrows():
        earlier = (ml["week_start"] < row["week_start"]).sum()
        assert row["train_rows"] == earlier       # nothing from the test week or later
    assert (result["prev_week"].to_numpy() ==
            ml.set_index("week_start").loc[result["week_start"], "lag_1"].to_numpy()).all()
