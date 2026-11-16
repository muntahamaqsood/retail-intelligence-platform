r"""
Leakage and consistency tests for the forecasting datasets.

Save as  tests/test_forecasting_features.py  and run from the project root:
    .\.venv\Scripts\python.exe -m pytest tests -v

Requires data/processed/*.csv (run src/prepare_forecasting.py first).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
VARIANTS = {"all": "demand_all", "adjusted": "demand_adjusted", "excl_dup": "demand_excl_dup"}
# columns that describe the observed week itself: must never be model inputs
FORBIDDEN = {"observed_trading_days", "units", "revenue", "invoices", "returned_units"}


@pytest.fixture(scope="module")
def weekly():
    p = PROC / "weekly_series.csv"
    if not p.exists():
        pytest.skip("run src/prepare_forecasting.py first")
    return pd.read_csv(p, parse_dates=["week_start"]).set_index("week_start")


def load_ml(name: str) -> pd.DataFrame:
    p = PROC / f"ml_{name}.csv"
    if not p.exists():
        pytest.skip(f"{p.name} not found; run src/prepare_forecasting.py first")
    return pd.read_csv(p, parse_dates=["week_start"])


@pytest.mark.parametrize("name", VARIANTS)
def test_no_observed_week_columns_in_model_files(name):
    assert FORBIDDEN.isdisjoint(load_ml(name).columns)


@pytest.mark.parametrize("name", VARIANTS)
def test_weeks_are_unique_and_increasing(name):
    ml = load_ml(name)
    assert ml["week_start"].is_unique and ml["week_start"].is_monotonic_increasing


@pytest.mark.parametrize("name,col", VARIANTS.items())
def test_target_matches_weekly_series(name, col, weekly):
    ml = load_ml(name)
    expected = weekly[col].reindex(ml["week_start"]).to_numpy()
    np.testing.assert_allclose(ml["target"].to_numpy(), expected)


@pytest.mark.parametrize("name,col", VARIANTS.items())
def test_lag_features_use_only_earlier_weeks(name, col, weekly):
    ml = load_ml(name)
    s = weekly[col]

    def past(days: int) -> np.ndarray:
        return s.reindex(ml["week_start"] - pd.Timedelta(days=days)).to_numpy()

    np.testing.assert_allclose(ml["lag_1"].to_numpy(), past(7))
    np.testing.assert_allclose(ml["lag_2"].to_numpy(), past(14))
    np.testing.assert_allclose(ml["roll_mean_4"].to_numpy(),
                               np.mean([past(7), past(14), past(21), past(28)], axis=0))
    np.testing.assert_allclose(ml["lag_52"].to_numpy(), past(364))  # NaN where unavailable
    assert (ml["lag_52"].notna() == ml["has_lag_52"]).all()


@pytest.mark.parametrize("name", VARIANTS)
def test_core_features_have_no_missing_values(name):
    ml = load_ml(name)
    assert ml[["target", "lag_1", "lag_2", "roll_mean_4"]].notna().all().all()


@pytest.mark.parametrize("name", VARIANTS)
def test_missing_and_partial_weeks_are_not_targets(name, weekly):
    ml = load_ml(name)
    bad = weekly[weekly["is_missing_week"] | weekly["is_partial_last_week"]].index
    assert not ml["week_start"].isin(bad).any()


def test_variants_only_remove_demand(weekly):
    ok = weekly["demand_all"].notna()
    assert ((weekly.loc[ok, "demand_adjusted"] <= weekly.loc[ok, "demand_all"])).all()
    assert ((weekly.loc[ok, "demand_excl_dup"] <= weekly.loc[ok, "demand_all"])).all()
    np.testing.assert_allclose(
        (weekly.loc[ok, "demand_all"] - weekly.loc[ok, "demand_adjusted"]).to_numpy(),
        weekly.loc[ok, "extreme_units_removed"].to_numpy())


def test_planned_calendar_features_are_plausible():
    ml = load_ml("all")
    assert ml["expected_trading_days"].between(0, 7).all()
    assert ml["iso_week"].between(1, 53).all()
