r"""
Retail Intelligence Platform - Streamlit dashboard.

Save as  app/dashboard.py  (create the app folder), then:
    .\.venv\Scripts\python.exe -m pip install streamlit
    .\.venv\Scripts\python.exe -m streamlit run app\dashboard.py

Reads (read-only):
    warehouse/retail.duckdb                 (build_warehouse.py)
    data/processed/weekly_series.csv        (prepare_forecasting.py)
    reports/forecast_*.csv                  (evaluate_forecasting.py)
    reports/stability_*.csv                 (analyze_stability.py, optional)
"""
from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.duckdb"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
CROSS_SHEET_DUPLICATES = 22_523
VARIANT_HELP = {
    "all": "Training data includes every demand-target invoice.",
    "adjusted": "Training data excludes 7 flagged extreme orders (>=25% of a week and >=10,000 units).",
    "excl_dup": "Training data excludes only invoice 524174 (suspected duplicate).",
}
MODEL_LABELS = {
    "prev_week": "Previous week", "moving_avg_4": "4-week moving average",
    "same_week_last_year": "Same week last year",
    "linear_regression": "Linear regression", "random_forest": "Random forest",
}

st.set_page_config(page_title="Retail Intelligence Platform", layout="wide")


@st.cache_data(show_spinner=False)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def read_csv(path: str, dates: tuple = ()) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=list(dates))


def have(path: Path, hint: str) -> bool:
    if path.exists():
        return True
    st.warning(f"`{path.name}` not found. {hint}")
    return False


st.title("Retail Intelligence Platform")
st.caption("Data engineering and demand forecasting on the public UCI Online Retail II dataset "
           "(a UK online retailer, Dec 2009 - Dec 2011). All forecasts are historical "
           "backtests, not live predictions.")

if not DB.exists():
    st.error("Warehouse not found. Run `src/build_warehouse.py` first.")
    st.stop()

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose a page",
        ["Overview", "Data quality", "Forecast results", "Stability and limitations"],
        index=0,
        key="dashboard_page"
    )

# ---------------------------------------------------------------- Overview
if page == "Overview":
    k = query("""
        SELECT COUNT(*) AS n_rows, MIN(CAST(invoice_ts AS DATE)) AS first_day,
               MAX(CAST(invoice_ts AS DATE)) AS last_day,
               COUNT(DISTINCT stock_code) AS products,
               COUNT(DISTINCT customer_id) FILTER (WHERE customer_id <> 0) AS customers
        FROM fact_sales""").iloc[0]
    c1, c2, c3, c4 = st.columns([1.2, 2.0, 0.8, 0.9])
    c1.metric("Transaction rows", f"{int(k['n_rows']):,}")
    c2.metric(
        "Period",
        f"{pd.Timestamp(k['first_day']):%Y}–{pd.Timestamp(k['last_day']):%Y}",
    )
    c3.metric("Stock codes", f"{int(k['products']):,}")
    c4.metric("Customers", f"{int(k['customers']):,}")

    st.caption(
        f"Full period: {pd.Timestamp(k['first_day']):%b %Y} to "
        f"{pd.Timestamp(k['last_day']):%b %Y}. "
        "Transaction rows are counted after removing cross-sheet duplicates."
    )

    st.subheader("Weekly demand (units)")
    if have(PROC / "weekly_series.csv", "Run src/prepare_forecasting.py."):
        weekly = read_csv(str(PROC / "weekly_series.csv"), ("week_start",)).set_index("week_start")
        weekly_plot = weekly[["demand_all", "demand_adjusted"]].rename(columns={
            "demand_all": "All demand-target invoices",
            "demand_adjusted": "Excluding flagged extreme orders"}).reset_index()
        weekly_long = weekly_plot.melt("week_start", var_name="Series", value_name="Units")
        weekly_chart = alt.Chart(weekly_long).mark_line().encode(
            x=alt.X("week_start:T", title="Week", scale=alt.Scale(
                domain=[weekly_plot["week_start"].min().isoformat(),
                        weekly_plot["week_start"].max().isoformat()])),
            y=alt.Y("Units:Q", title="Units", scale=alt.Scale(zero=True)),
            color=alt.Color("Series:N", title="Demand series"),
            tooltip=[alt.Tooltip("week_start:T", title="Week"), "Series:N",
                     alt.Tooltip("Units:Q", format=",.0f")],
        ).properties(height=350)
        st.altair_chart(weekly_chart, use_container_width=True)
        missing = ", ".join(weekly.index[weekly["is_missing_week"]].strftime("%Y-%m-%d"))
        st.caption(f"Weeks with no recorded sales are left as gaps, not zeros: {missing}. "
                   "The final week (data ends mid-week) is excluded from modelling.")

# ------------------------------------------------------------ Data quality
if page == "Data quality":
    st.subheader("Cleaning and classification summary")
    f = query("""
        SELECT COUNT(*) AS total,
               SUM(CAST(is_cancellation AS INT)) AS cancellations,
               SUM(CAST(is_nonpositive_qty AS INT)) AS nonpositive_qty,
               SUM(CAST(is_nonpositive_price AS INT)) AS nonpositive_price,
               SUM(CAST(is_admin_code AS INT)) AS admin_codes,
               SUM(CAST(is_missing_customer AS INT)) AS missing_customer,
               SUM(CAST(is_matched_pair AS INT)) AS matched_pairs,
               SUM(CAST(is_valid_sale AS INT)) AS valid_sales,
               SUM(CAST(in_demand_target AS INT)) AS demand_target
        FROM fact_sales""").iloc[0]
    total = int(f["total"])
    rows = [
        ("Cross-sheet duplicate rows removed", CROSS_SHEET_DUPLICATES),
        ("Cancellation lines (kept, flagged)", f["cancellations"]),
        ("Quantity <= 0 (kept, flagged)", f["nonpositive_qty"]),
        ("Price <= 0 (kept, flagged)", f["nonpositive_price"]),
        ("Administrative stock codes (kept, flagged)", f["admin_codes"]),
        ("Missing customer ID (kept as customer 0)", f["missing_customer"]),
        ("Rows in matched order/cancellation pairs", f["matched_pairs"]),
        ("Valid sale lines", f["valid_sales"]),
        ("Demand-target lines (valid, minus matched pairs)", f["demand_target"]),
    ]
    st.dataframe(pd.DataFrame({
        "Item": [r[0] for r in rows],
        "Rows": [int(r[1]) for r in rows],
        "% of warehouse rows": [round(int(r[1]) / total * 100, 2) for r in rows],
    }), hide_index=True, use_container_width=True)
    st.caption("Categories overlap, so they must not be added together. Original records are "
               "preserved in the warehouse; exclusions happen through flags.")

    st.subheader("Large invoices: what dominates a week?")
    cs, cu = st.columns(2)
    share_thr = cs.slider("Minimum share of the week's units", 0.05, 0.50, 0.25, 0.05)
    min_units = cu.slider("Minimum invoice size (units)", 1000, 40000, 10000, 1000)
    big = query("""
        WITH inv AS (
            SELECT invoice_no,
                   CAST(date_trunc('week', date_key) AS DATE) AS week_start,
                   SUM(quantity) AS units, COUNT(*) AS lines
            FROM fact_sales WHERE in_demand_target
            GROUP BY invoice_no, CAST(date_trunc('week', date_key) AS DATE)
        ), w AS (
            SELECT *, units / SUM(units) OVER (PARTITION BY week_start) AS share FROM inv
        )
        SELECT invoice_no, week_start, units, lines,
               ROUND(share * 100, 1) AS pct_of_week
        FROM w WHERE share >= ? AND units >= ? ORDER BY share DESC""",
        (float(share_thr), float(min_units)))
    st.write(f"{len(big)} invoice(s) match the current slider settings.")
    st.caption("The forecasting experiment used a fixed rule: an invoice must represent "
               "at least 25% of its week's units AND contain at least 10,000 units "
               "(7 historical invoices). Changing these sliders only filters this table; "
               "it does not retrain models or change saved forecasts.")
    st.dataframe(big, hide_index=True, use_container_width=True)
    st.info("Invoices 518505 and 524174 contain the same 45 product lines, quantities and "
            "prices (87,167 units, GBP 11,880.84) under different customers and dates. "
            "This is flagged as a suspected duplicate; the data cannot confirm it. "
            "Some other large invoices may be genuine wholesale orders.")

# --------------------------------------------------------- Forecast results
if page == "Forecast results":
    pred_path, ev_path = REPORTS / "forecast_predictions.csv", REPORTS / "forecast_evaluation.csv"
    if have(pred_path, "Run src/evaluate_forecasting.py.") and \
            have(ev_path, "Run src/evaluate_forecasting.py."):
        pred = read_csv(str(pred_path), ("week_start",))
        ev = read_csv(str(ev_path))
        variant = st.radio("Training-data variant", list(VARIANT_HELP), horizontal=True)
        st.caption(VARIANT_HELP[variant])
        chosen = st.multiselect("Methods to plot", list(MODEL_LABELS),
                                default=["random_forest", "moving_avg_4"],
                                format_func=MODEL_LABELS.get)
        d = pred[pred["variant"] == variant].set_index("week_start")
        forecast_plot = d[["actual"] + chosen].rename(
            columns={"actual": "Actual", **MODEL_LABELS}).reset_index()
        forecast_long = forecast_plot.melt("week_start", var_name="Series", value_name="Units")
        forecast_chart = alt.Chart(forecast_long).mark_line().encode(
            x=alt.X("week_start:T", title="Test week", scale=alt.Scale(
                domain=[forecast_plot["week_start"].min().isoformat(),
                        forecast_plot["week_start"].max().isoformat()])),
            y=alt.Y("Units:Q", title="Units", scale=alt.Scale(zero=True)),
            color=alt.Color("Series:N", title="Series"),
            tooltip=[alt.Tooltip("week_start:T", title="Week"), "Series:N",
                     alt.Tooltip("Units:Q", format=",.0f")],
        ).properties(height=380)
        st.altair_chart(forecast_chart, use_container_width=True)

        st.subheader("Accuracy over the 44 test weeks (2011)")
        t = ev[ev["variant"] == variant].drop(columns="variant").copy()
        t["model"] = t["model"].map(MODEL_LABELS)
        st.dataframe(t, hide_index=True, use_container_width=True)
        mae_chart = alt.Chart(t).mark_bar().encode(
            x=alt.X("MAE:Q", title="MAE (units per week)", scale=alt.Scale(zero=True)),
            y=alt.Y("model:N", title=None, sort="x"),
            tooltip=["model:N", alt.Tooltip("MAE:Q", format=",.0f")],
        ).properties(height=250)
        st.altair_chart(mae_chart, use_container_width=True)
        st.caption("Expanding-window walk-forward: each week is predicted by models trained only on "
                   "earlier weeks. MAE/RMSE are in units; lower is better. Random forest uses seed 42 "
                   "here; see the stability tab for results across seeds.")

# --------------------------------------------------- Stability / limitations
if page == "Stability and limitations":
    st.subheader("How reliable are the differences?")
    for fname, title, note in [
        ("stability_paired.csv", "Paired comparisons (moving-block bootstrap, 95% interval)",
         "If the interval includes 0 the data cannot separate the two methods."),
        ("stability_by_period.csv", "MAE by period",
         "Shows where cleaning the training data helped and where it did not."),
        ("stability_seeds.csv", "Random forest across 5 random seeds",
         "Measures model randomness only, not uncertainty from the choice of test weeks."),
    ]:
        p = REPORTS / fname
        st.markdown(f"**{title}**")
        if p.exists():
            st.dataframe(read_csv(str(p)), hide_index=True, use_container_width=True)
            st.caption(note)
        else:
            st.caption(f"`{fname}` not found. Run src/analyze_stability.py.")

    st.subheader("Limitations")
    st.markdown("""
- Only 44 test weeks, from one retailer and one year; results are **exploratory**.
- The best result was picked from 15 method and data-variant combinations on the same test weeks, so it is optimistic.
- No learned model was clearly better than a 4-week moving average.
- Cleaning extreme orders mainly helped early in 2011, when training data was scarce.
- Some excluded invoices may be genuine wholesale demand; the suspected duplicate is unconfirmed.
- Data is an online retailer's history up to December 2011, not point-of-sale data and not live.
- A seasonal lag could not be used as a model feature because there are only two years of data.
""")
