"""Build the Retail Intelligence DuckDB warehouse.

From the project root on Windows:
    python src/build_warehouse.py

Input: data/interim/transactions_flagged.csv
Output: warehouse/retail.duckdb

Requires: pandas, duckdb
"""
from __future__ import annotations

from pathlib import Path
import os
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'interim' / 'transactions_flagged.csv'
DB_PATH = ROOT / 'warehouse' / 'retail.duckdb'
TEMP_PATH = ROOT / 'warehouse' / 'retail_building.duckdb'
PAIR_WINDOW_HOURS = 24

# Provisional business rules; review against reports/stockcode_review.csv.
ADMIN_CODES = {
    'POST', 'D', 'M', 'BANK CHARGES', 'AMAZONFEE', 'DOT',
    'CRUK', 'S', 'B', 'ADJUST', 'ADJUST2', 'C2',
    'PADS', 'C3',
}
ADMIN_PREFIXES = ('GIFT_', 'TEST')


def admin_code(value: object) -> bool:
    if pd.isna(value):
        return False
    code = str(value).strip().upper()
    return code in ADMIN_CODES or code.startswith(ADMIN_PREFIXES)


def load_staging() -> pd.DataFrame:
    if not SOURCE.exists():
        raise FileNotFoundError(f'{SOURCE} not found. Run check_forecasting.py first.')
    raw = pd.read_csv(
        SOURCE,
        dtype={'Invoice': 'string', 'StockCode': 'string', 'Customer ID': 'string'},
        parse_dates=['InvoiceDate'], low_memory=False,
    )
    required = ['Invoice', 'StockCode', 'Description', 'Quantity', 'InvoiceDate',
                'Price', 'Customer ID', 'Country']
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f'Missing required input columns: {missing}')
    sheet_column = 'sheet_name' if 'sheet_name' in raw.columns else (
        'source_sheet' if 'source_sheet' in raw.columns else None
    )
    customers = pd.to_numeric(raw['Customer ID'], errors='coerce').astype('Int64')
    df = pd.DataFrame({
        'line_id': pd.RangeIndex(1, len(raw) + 1, dtype='int64'),
        'invoice_no': raw['Invoice'].str.strip(),
        'stock_code': raw['StockCode'].str.strip(),
        'description': raw['Description'],
        'quantity': pd.to_numeric(raw['Quantity'], errors='coerce'),
        'invoice_ts': raw['InvoiceDate'],
        'unit_price': pd.to_numeric(raw['Price'], errors='coerce'),
        'customer_id': customers,
        'country': raw['Country'],
        'sheet_name': raw[sheet_column] if sheet_column else pd.Series(pd.NA, index=raw.index, dtype='string'),
    })
    df['is_cancellation'] = df['invoice_no'].str.upper().str.startswith('C', na=False)
    df['is_nonpositive_qty'] = df['quantity'].le(0).fillna(True)
    df['is_nonpositive_price'] = df['unit_price'].le(0).fillna(True)
    df['is_admin_code'] = df['stock_code'].map(admin_code)
    df['is_missing_customer'] = df['customer_id'].isna()
    df['is_valid_sale'] = (
        ~df['is_cancellation'] & ~df['is_nonpositive_qty']
        & ~df['is_nonpositive_price'] & ~df['is_admin_code']
        & df['invoice_ts'].notna() & df['stock_code'].notna()
    )
    return df


def match_pairs(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One-to-one candidate matches, prioritizing nearest earlier orders.

    Same customer, SKU, exact positive quantity, unit price, within 24h.
    Uses DuckDB joins to avoid a large pandas intermediate table.
    Matching is a heuristic, not proof of a return or cancellation.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE candidate_pairs AS
        SELECT o.line_id AS order_line_id, c.line_id AS cancel_line_id,
               o.invoice_no AS order_invoice, c.invoice_no AS cancel_invoice,
               o.customer_id, o.stock_code, o.unit_price,
               o.quantity AS units,
               o.invoice_ts AS order_time, c.invoice_ts AS cancel_time,
               date_diff('minute', o.invoice_ts, c.invoice_ts) AS minutes_apart
        FROM stg_transactions o JOIN stg_transactions c
          ON o.customer_id = c.customer_id
         AND o.stock_code = c.stock_code
         AND o.unit_price = c.unit_price
         AND o.quantity = -c.quantity
        WHERE o.customer_id IS NOT NULL
          AND o.is_valid_sale
          AND c.is_cancellation AND c.quantity < 0
          AND NOT c.is_admin_code
          AND c.unit_price > 0
          AND c.invoice_ts >= o.invoice_ts
          AND c.invoice_ts <= o.invoice_ts + INTERVAL '{PAIR_WINDOW_HOURS} HOURS'
          AND o.invoice_no <> c.invoice_no
    """)
    # Greedy, one-to-one: nearest time first, then stable line IDs.
    # Rank the candidate pairs in Python only after reducing the join to plausible pairs.
    pairs = con.execute('''
        SELECT * FROM candidate_pairs
        ORDER BY minutes_apart, cancel_line_id, order_line_id
    ''').df()
    used_orders, used_cancels, chosen = set(), set(), []
    for row in pairs.itertuples(index=False):
        if row.order_line_id not in used_orders and row.cancel_line_id not in used_cancels:
            chosen.append(row)
            used_orders.add(row.order_line_id)
            used_cancels.add(row.cancel_line_id)
    if chosen:
        selected = pd.DataFrame(chosen, columns=pairs.columns)
    else:
        selected = pairs.iloc[0:0].copy()
    con.register('selected_pairs_df', selected)
    con.execute('CREATE OR REPLACE TABLE matched_pairs AS SELECT * FROM selected_pairs_df')
    con.execute('''
        CREATE OR REPLACE TABLE stg_transactions AS
        SELECT s.*, (m.line_id IS NOT NULL) AS is_matched_pair
        FROM stg_transactions s
        LEFT JOIN (
            SELECT order_line_id AS line_id FROM matched_pairs
            UNION ALL
            SELECT cancel_line_id AS line_id FROM matched_pairs
        ) m USING (line_id)
    ''')
    return selected


def create_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute('''
        CREATE OR REPLACE TABLE dim_date AS
        SELECT CAST(d AS DATE) AS date_key,
               year(d) AS year, month(d) AS month,
               isodow(d) AS day_of_week, weekofyear(d) AS iso_week,
               CAST(date_trunc('week', d) AS DATE) AS week_start,
               isodow(d) >= 6 AS is_weekend
        FROM generate_series(
            (SELECT CAST(min(invoice_ts) AS DATE) FROM stg_transactions),
            (SELECT CAST(max(invoice_ts) AS DATE) FROM stg_transactions),
            INTERVAL 1 DAY
        ) AS t(d)
    ''')
    con.execute('''
        CREATE OR REPLACE TABLE dim_product AS
        SELECT stock_code, mode(description) AS description,
               bool_or(is_admin_code) AS is_admin_code
        FROM stg_transactions WHERE stock_code IS NOT NULL
        GROUP BY stock_code
    ''')
    con.execute('''
        CREATE OR REPLACE TABLE dim_customer AS
        SELECT customer_id, mode(country) AS most_common_country,
               min(CAST(invoice_ts AS DATE)) AS first_seen_date
        FROM stg_transactions
        WHERE customer_id IS NOT NULL AND customer_id <> 0
        GROUP BY customer_id
        UNION ALL
        SELECT CAST(0 AS BIGINT), 'Unknown / guest', CAST(NULL AS DATE)
    ''')
    con.execute('''
        CREATE OR REPLACE TABLE fact_sales AS
        SELECT line_id, invoice_no, stock_code,
               coalesce(customer_id, 0) AS customer_id,
               CAST(invoice_ts AS DATE) AS date_key, invoice_ts,
               quantity, unit_price, quantity * unit_price AS line_amount,
               country, sheet_name,
               is_cancellation, is_nonpositive_qty, is_nonpositive_price,
               is_admin_code, is_missing_customer, is_matched_pair,
               is_valid_sale,
               (is_valid_sale AND NOT is_matched_pair) AS in_demand_target
        FROM stg_transactions
    ''')
    con.execute('''
        CREATE OR REPLACE VIEW v_weekly_demand AS
        WITH cal AS (
            SELECT CAST(w AS DATE) AS week_start
            FROM generate_series(
                (SELECT CAST(date_trunc('week', min(invoice_ts)) AS DATE) FROM stg_transactions),
                (SELECT CAST(date_trunc('week', max(invoice_ts)) AS DATE) FROM stg_transactions),
                INTERVAL 7 DAY
            ) AS t(w)
        ), agg AS (
            SELECT CAST(date_trunc('week', date_key) AS DATE) AS week_start,
                   sum(quantity) FILTER (WHERE in_demand_target) AS units,
                   sum(line_amount) FILTER (WHERE in_demand_target) AS revenue,
                   count(DISTINCT invoice_no) FILTER (WHERE in_demand_target) AS invoices,
                   count(DISTINCT date_key) FILTER (WHERE in_demand_target) AS observed_trading_days,
                   sum(quantity) FILTER (WHERE is_cancellation AND NOT is_admin_code
                                         AND NOT is_matched_pair) AS returned_units
            FROM fact_sales GROUP BY 1
        )
        SELECT cal.week_start, agg.units, agg.revenue, agg.invoices,
               agg.observed_trading_days, agg.returned_units,
               agg.units IS NULL AS is_missing_week,
               cal.week_start = (
                   SELECT CAST(date_trunc('week', max(invoice_ts)) AS DATE)
                   FROM stg_transactions
               ) AS is_partial_last_week
        FROM cal LEFT JOIN agg USING (week_start)
    ''')


def integrity_checks(con: duckdb.DuckDBPyConnection, expected_rows: int) -> None:
    for table in ('stg_transactions', 'fact_sales'):
        count = con.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
        assert count == expected_rows, f'{table}: {count} != {expected_rows}'
    assert con.execute('SELECT count(*) - count(DISTINCT line_id) FROM fact_sales').fetchone()[0] == 0
    checks = {
        'product': '''SELECT count(*) FROM fact_sales f LEFT JOIN dim_product p
                      USING (stock_code) WHERE f.stock_code IS NOT NULL AND p.stock_code IS NULL''',
        'customer': '''SELECT count(*) FROM fact_sales f LEFT JOIN dim_customer c
                       USING (customer_id) WHERE c.customer_id IS NULL''',
        'date': '''SELECT count(*) FROM fact_sales f LEFT JOIN dim_date d
                   USING (date_key) WHERE f.date_key IS NOT NULL AND d.date_key IS NULL''',
    }
    for name, sql in checks.items():
        assert con.execute(sql).fetchone()[0] == 0, f'Orphan {name} keys'
    assert con.execute('SELECT count(*) FROM fact_sales WHERE is_matched_pair').fetchone()[0] == 2 * con.execute('SELECT count(*) FROM matched_pairs').fetchone()[0]
    print(f'Integrity checks passed: {expected_rows:,} staging/fact rows, no orphan keys.')


def diagnostics(con: duckdb.DuckDBPyConnection) -> None:
    count = con.execute('SELECT count(*) FROM matched_pairs').fetchone()[0]
    print(f'\nMatched order/cancellation pairs (24-hour heuristic): {count:,}')
    print(con.execute('''
        SELECT customer_id, stock_code, units, unit_price,
               order_invoice, cancel_invoice, minutes_apart
        FROM matched_pairs ORDER BY units DESC LIMIT 10
    ''').df().to_string(index=False))
    print('\nTable row counts:')
    for table in ('stg_transactions', 'fact_sales', 'dim_date', 'dim_product', 'dim_customer'):
        n = con.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
        print(f'  {table}: {n:,}')
    for label, sql in [
        ('Valid sale rows', 'SELECT count(*) FROM fact_sales WHERE is_valid_sale'),
        ('Demand-target rows', 'SELECT count(*) FROM fact_sales WHERE in_demand_target'),
    ]:
        print(f'{label}: {con.execute(sql).fetchone()[0]:,}')
    print('\nTop 8 weeks by demand-target units:')
    print(con.execute('''
        SELECT week_start, units, invoices, observed_trading_days
        FROM v_weekly_demand WHERE units IS NOT NULL
        ORDER BY units DESC LIMIT 8
    ''').df().to_string(index=False))
    print('\nTop 10 invoices in week starting 2010-09-27:')
    print(con.execute('''
        SELECT invoice_no, customer_id, sum(quantity) AS units,
               count(*) AS lines, any_value(country) AS country
        FROM fact_sales
        WHERE date_key >= DATE '2010-09-27' AND date_key < DATE '2010-10-04'
          AND in_demand_target
        GROUP BY invoice_no, customer_id ORDER BY units DESC LIMIT 10
    ''').df().to_string(index=False))
    print('\nMissing or partial weeks:')
    print(con.execute('''
        SELECT week_start, is_missing_week, is_partial_last_week
        FROM v_weekly_demand
        WHERE is_missing_week OR is_partial_last_week ORDER BY week_start
    ''').df().to_string(index=False))


def main() -> None:
    print('Building Retail Intelligence warehouse...')
    stg = load_staging()
    print(f'Loaded {len(stg):,} rows')
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TEMP_PATH.exists():
        TEMP_PATH.unlink()
    con = duckdb.connect(str(TEMP_PATH))
    try:
        con.register('input_df', stg)
        con.execute('CREATE TABLE stg_transactions AS SELECT * FROM input_df')
        con.unregister('input_df')
        pairs = match_pairs(con)
        print(f'Candidate pairs selected: {len(pairs):,}')
        create_schema(con)
        integrity_checks(con, len(stg))
        diagnostics(con)
    except Exception:
        con.close()
        if TEMP_PATH.exists():
            TEMP_PATH.unlink()
        raise
    else:
        con.close()
        os.replace(TEMP_PATH, DB_PATH)
        print(f'\nWarehouse saved: {DB_PATH}')


if __name__ == '__main__':
    main()
