r"""Read-only sensitivity check for cancellation windows and extreme invoices.

From the project root:
    .\.venv\Scripts\python.exe src\sensitivity_check.py

Uses the same candidate filters and greedy one-to-one selection as build_warehouse.py.
Does not rebuild or modify the DuckDB warehouse.
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'warehouse' / 'retail.duckdb'
WINDOWS = (6, 24, 72)


def matching_pairs(con, hours):
    candidates = con.execute(f"""
        SELECT o.line_id AS order_line_id, c.line_id AS cancel_line_id,
               o.quantity AS units,
               date_diff('minute', o.invoice_ts, c.invoice_ts) AS minutes_apart
        FROM stg_transactions o
        JOIN stg_transactions c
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
          AND c.invoice_ts <= o.invoice_ts + INTERVAL '{int(hours)} HOURS'
          AND o.invoice_no <> c.invoice_no
        ORDER BY minutes_apart, cancel_line_id, order_line_id
    """).df()
    used_orders, used_cancels, selected = set(), set(), []
    for r in candidates.itertuples(index=False):
        if r.order_line_id not in used_orders and r.cancel_line_id not in used_cancels:
            selected.append((r.order_line_id, r.cancel_line_id, r.units))
            used_orders.add(r.order_line_id)
            used_cancels.add(r.cancel_line_id)
    return pd.DataFrame(selected, columns=['order_line_id', 'cancel_line_id', 'units'])


def window_sensitivity(con):
    print('PART 1 - CANCELLATION-WINDOW SENSITIVITY')
    base = con.execute("""
        SELECT line_id, CAST(date_trunc('week', date_key) AS DATE) AS week_start,
               quantity
        FROM fact_sales WHERE is_valid_sale
    """).df()
    weekly, pairs = {}, {}
    for h in WINDOWS:
        m = matching_pairs(con, h)
        pairs[h] = m
        kept = base.loc[~base['line_id'].isin(m['order_line_id'])]
        weekly[h] = kept.groupby('week_start')['quantity'].sum()
    actual = con.execute('SELECT order_line_id, cancel_line_id FROM matched_pairs').df()
    actual_set = set(map(tuple, actual[['order_line_id', 'cancel_line_id']].itertuples(index=False, name=None)))
    simulated_set = set(map(tuple, pairs[24][['order_line_id', 'cancel_line_id']].itertuples(index=False, name=None)))
    print(f'24h reproduction: simulated {len(simulated_set):,}, stored {len(actual_set):,}; '
          f'identical pair IDs: {actual_set == simulated_set}')
    if actual_set != simulated_set:
        print('WARNING: 24h simulated matching differs from stored matches. Investigate before interpreting results.')
    ref = weekly[24]
    rows = []
    for h in WINDOWS:
        difference = weekly[h].reindex(ref.index) - ref
        pct = (difference / ref.replace(0, float('nan')) * 100).fillna(0)
        worst = pct.abs().idxmax() if not pct.empty else None
        rows.append({
            'window_hours': h,
            'pairs': len(pairs[h]),
            'units_removed': int(pairs[h]['units'].sum()),
            'weeks_over_1pct_vs_24h': int((pct.abs() > 1).sum()),
            'max_abs_weekly_diff_pct': round(float(pct.abs().max()), 2),
            'worst_week': str(worst),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def extreme_candidates(con):
    print('\nPART 2 - EXTREME-INVOICE CANDIDATES')
    inv = con.execute("""
        SELECT invoice_no, customer_id,
               CAST(date_trunc('week', MIN(date_key)) AS DATE) AS week_start,
               SUM(quantity) AS units, COUNT(*) AS lines
        FROM fact_sales WHERE in_demand_target
        GROUP BY invoice_no, customer_id
    """).df()
    inv['week_total'] = inv.groupby('week_start')['units'].transform('sum')
    inv['share_of_week'] = inv['units'] / inv['week_total']
    print(f'Invoices in demand target: {len(inv):,}')
    print(f"99th percentile invoice size: {inv['units'].quantile(.99):,.0f} units")
    print(f"99.9th percentile invoice size: {inv['units'].quantile(.999):,.0f} units")
    for threshold in (.05, .10, .15, .25):
        print(f'Invoices >= {threshold:.0%} of their week: '
              f'{int((inv["share_of_week"] >= threshold).sum())}')
    top = inv.sort_values('share_of_week', ascending=False).head(15).copy()
    top['share_of_week_pct'] = (top['share_of_week'] * 100).round(1)
    print('\nTop 15 invoices by share of weekly demand:')
    print(top[['invoice_no', 'customer_id', 'week_start', 'units', 'lines',
               'share_of_week_pct']].to_string(index=False))
    print('\nNote: partial and holiday-shortened weeks can inflate invoice share.')


def main():
    if not DB.exists():
        raise FileNotFoundError(f'Warehouse not found: {DB}')
    con = duckdb.connect(str(DB), read_only=True)
    try:
        window_sensitivity(con)
        extreme_candidates(con)
    finally:
        con.close()


if __name__ == '__main__':
    main()
