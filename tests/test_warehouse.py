r"""
Warehouse tests. Save as  tests/test_warehouse.py  and run from the project root:

    .\.venv\Scripts\python.exe -m pytest tests -v

Requires the warehouse to be built first (src/build_warehouse.py).
The idempotency test rebuilds the warehouse twice, so it only runs when you set:
    $env:RETAIL_TEST_REBUILD = "1"
"""
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.duckdb"
BUILD = ROOT / "src" / "build_warehouse.py"


@pytest.fixture
def con():
    # function-scoped so no connection stays open while the rebuild test runs
    if not DB.exists():
        pytest.skip("warehouse not built yet")
    c = duckdb.connect(str(DB), read_only=True)
    yield c
    c.close()


def scalar(con, sql, params=None):
    return con.execute(sql, params or []).fetchone()[0]


# ---------- structure and integrity ----------

def test_staging_and_fact_have_same_row_count(con):
    assert scalar(con, "SELECT COUNT(*) FROM stg_transactions") == \
           scalar(con, "SELECT COUNT(*) FROM fact_sales")


def test_line_ids_are_unique(con):
    assert scalar(con, "SELECT COUNT(*) - COUNT(DISTINCT line_id) FROM fact_sales") == 0


@pytest.mark.parametrize("dim,key", [
    ("dim_product", "stock_code"),
    ("dim_customer", "customer_id"),
    ("dim_date", "date_key"),
])
def test_no_orphan_foreign_keys(con, dim, key):
    n = scalar(con, f"""SELECT COUNT(*) FROM fact_sales f
                        LEFT JOIN {dim} d USING ({key}) WHERE d.{key} IS NULL""")
    assert n == 0


def test_unknown_customers_are_kept_not_dropped(con):
    unknown = scalar(con, "SELECT COUNT(*) FROM fact_sales WHERE customer_id = 0")
    flagged = scalar(con, "SELECT COUNT(*) FROM fact_sales WHERE is_missing_customer")
    assert unknown == flagged > 0


# ---------- cleaning rules ----------

def test_demand_target_is_subset_of_valid_sales(con):
    assert scalar(con, "SELECT COUNT(*) FROM fact_sales "
                       "WHERE in_demand_target AND NOT is_valid_sale") == 0


def test_demand_target_excludes_invalid_rows(con):
    n = scalar(con, """SELECT COUNT(*) FROM fact_sales WHERE in_demand_target AND
                       (is_cancellation OR is_admin_code OR quantity <= 0 OR unit_price <= 0)""")
    assert n == 0


@pytest.mark.parametrize("code", ["POST", "DOT", "M", "D", "BANK CHARGES", "AMAZONFEE"])
def test_known_admin_codes_are_flagged(con, code):
    n = scalar(con, "SELECT COUNT(*) FROM fact_sales WHERE stock_code = ? AND NOT is_admin_code",
               [code])
    assert n == 0


def test_dcgs_merchandise_is_not_treated_as_admin(con):
    # Regression test for the first-pass rule that wrongly excluded these products
    assert scalar(con, "SELECT COUNT(*) FROM fact_sales "
                       "WHERE stock_code LIKE 'DCGS%' AND is_admin_code") == 0


# ---------- matched order / cancellation pairs ----------

def test_matched_pairs_are_balanced(con):
    cancels = scalar(con, "SELECT COUNT(*) FROM fact_sales WHERE is_matched_pair AND is_cancellation")
    orders = scalar(con, "SELECT COUNT(*) FROM fact_sales WHERE is_matched_pair AND NOT is_cancellation")
    assert cancels == orders > 0


def test_matched_orders_are_removed_from_demand_target(con):
    assert scalar(con, "SELECT COUNT(*) FROM fact_sales "
                       "WHERE is_matched_pair AND in_demand_target") == 0


@pytest.mark.parametrize("invoice", ["581483", "541431"])
def test_known_large_orders_are_flagged_as_matched(con, invoice):
    n = scalar(con, "SELECT COUNT(*) FROM fact_sales "
                    "WHERE invoice_no = ? AND is_matched_pair", [invoice])
    assert n >= 1


# ---------- weekly calendar ----------

def test_weekly_calendar_has_no_gaps(con):
    n, lo, hi = con.execute(
        "SELECT COUNT(*), MIN(week_start), MAX(week_start) FROM v_weekly_demand").fetchone()
    assert n == (hi - lo).days // 7 + 1


def test_missing_weeks_are_null_not_zero(con):
    rows = con.execute("SELECT week_start, units FROM v_weekly_demand WHERE is_missing_week").fetchall()
    assert {r[0] for r in rows} == {dt.date(2009, 12, 28), dt.date(2010, 12, 27)}
    assert all(r[1] is None for r in rows)


def test_exactly_one_partial_final_week(con):
    assert scalar(con, "SELECT COUNT(*) FROM v_weekly_demand WHERE is_partial_last_week") == 1


# ---------- repeatability ----------

def _snapshot():
    c = duckdb.connect(str(DB), read_only=True)
    try:
        return c.execute("""SELECT COUNT(*), SUM(quantity), ROUND(SUM(line_amount), 2),
                                   SUM(CAST(is_matched_pair AS INT)),
                                   SUM(CAST(in_demand_target AS INT))
                            FROM fact_sales""").fetchone()
    finally:
        c.close()


@pytest.mark.skipif(os.environ.get("RETAIL_TEST_REBUILD") != "1",
                    reason="set RETAIL_TEST_REBUILD=1 to run the (slow) rebuild test")
def test_rebuilding_twice_gives_identical_results():
    subprocess.run([sys.executable, str(BUILD)], check=True, cwd=ROOT)
    first = _snapshot()
    subprocess.run([sys.executable, str(BUILD)], check=True, cwd=ROOT)
    assert _snapshot() == first
