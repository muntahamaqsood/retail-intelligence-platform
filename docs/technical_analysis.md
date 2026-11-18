# Retail Intelligence Platform — Technical Analysis

This is where I explain the data issues I found, the decisions I made, and how I checked the forecasting results. It goes into more detail than the [README](../README.md). The experiments use historical data; this is not a deployed forecasting service.

## 1. Dataset and warehouse

The public [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) contains transactions from a UK e-commerce retailer between December 2009 and December 2011.

| Measure | Result |
|---|---:|
| Original rows across two worksheets | 1,067,371 |
| Cross-sheet overlapping rows removed | 22,523 |
| Warehouse rows retained | 1,044,848 |
| Stock codes | 5,304 |
| Identified customers | 5,942 |
| Demand-target invoices | 39,400 |
| Forecast test weeks | 44 (2011) |

The warehouse contains `stg_transactions`, `fact_sales`, `dim_date`, `dim_product`, `dim_customer`, and `v_weekly_demand`. The staging table preserves quality flags. Missing customer IDs are represented by the unknown customer key `0`, rather than removing the associated sales.

## 2. Data quality decisions

| Issue | Observation | Treatment |
|---|---|---|
| Overlapping exports | 22,523 cross-sheet duplicate rows | Removed overlapping copies, but did not automatically remove identical-looking lines within one sheet |
| Cancellation records | 19,165 cancellation lines | Preserved and flagged; excluded from positive demand |
| Nonpositive quantities | 22,557 lines | Excluded from valid-sale demand |
| Nonpositive prices | 6,029 lines | Excluded from valid-sale demand |
| Administrative stock codes | 5,831 lines | Used an explicit code list rather than a broad pattern |
| Missing customer IDs | 235,287 lines | Preserved with unknown customer key `0` |
| Candidate order/cancellation matches | 1,344 pairs at 24 hours | Excluded matched positive order lines from the demand target; kept records and matching evidence |
| Missing weeks | Weeks beginning 28 Dec 2009 and 27 Dec 2010 | Left missing rather than inventing zero demand |
| Partial final week | Source ends 9 Dec 2011 | Excluded incomplete final week from modelling |

**A mistake I caught:** My first stock-code rule was too broad and filtered out 126 legitimate sale lines. I fixed the rule, recovered those lines, and added a regression test so the same mistake would be easier to catch later.

### Cancellation matching sensitivity

Candidate pairs depended on the time window:

| Matching window | Candidate pairs |
|---|---:|
| 6 hours | 1,237 |
| 24 hours | 1,344 |
| 72 hours | 1,764 |

Relative to the 24-hour version, the maximum weekly-demand difference was **1.93%**. I kept the 24-hour window as a practical rule, but it does not prove that every match is a real cancellation.

### Unusual invoices and possible duplication

Seven invoices met the experiment threshold of **at least 25% of a week's units and at least 10,000 units**. All seven were from **2010**. Removing them from the **historical weekly demand series** therefore did not alter the actual targets for the 44 evaluated weeks in 2011.

Invoices `518505` and `524174` each contained the same 45 product lines, quantities and prices: **87,167 units** and **£11,880.84** per invoice. Their customers and dates differed. The matching details made me suspicious, but they are not enough to prove that one invoice is a duplicate. The `excl_dup` experiment removes the later invoice (`524174`) from historical weekly demand.

No invoice among the 39,400 demand-target invoices spanned multiple weeks; this supports calculating each large invoice's share of its corresponding weekly total.

A sample of the 15 largest transaction lines is available in [largest_transactions_sanitised.csv](../reports/largest_transactions_sanitised.csv). Customer IDs have been removed from this published report; invoice numbers, product codes and timestamps remain, so the records can still be linked to the original public dataset.

## 3. Forecasting and leakage prevention

**Target:** total units sold per week.

I used previous demand, a four-week rolling average, calendar information and expected trading days as features. The model does **not** use the number of trading days observed during the week being predicted, because that would reveal future information.

Five methods were evaluated: previous week, four-week moving average, same week last year, linear regression and random forest. Machine-learning models were evaluated using **expanding-window walk-forward** testing across 44 weeks in 2011, with training restricted to earlier observations.

Three historical-demand variants were compared:

- `all`: all valid demand-target invoices
- `adjusted`: seven exceptionally large invoices from 2010 removed from historical weekly demand
- `excl_dup`: invoice `524174`, the later suspected duplicate, removed from historical weekly demand

**How I kept the comparison consistent:** The actual demand in the 2011 test weeks stays the same for all three variants. Only the historical data used to make predictions changes.

## 4. Complete forecasting results

MAE is mean absolute error in **weekly units**; lower is better.

| Method | `all` | `adjusted` | `excl_dup` |
|---|---:|---:|---:|
| Previous week | 19,277 | 19,277 | 19,277 |
| Four-week moving average | **15,805** | 15,805 | **15,805** |
| Same week last year | 25,072 | 17,008 | 23,091 |
| Linear regression | 17,685 | 16,894 | 16,655 |
| Random forest, seed 42 | 17,937 | 14,933 | 18,111 |
| Random forest, five-seed mean ± SD | 18,218 ± 300 | **15,225 ± 183** | 18,297 ± 391 |

**Table interpretation:** For the main comparison, I used the five-seed random forest average rather than choosing the best result from a single random seed. Bold highlights the lowest MAE among those main comparisons.

For random forest, the five-seed mean improved from **18,218** on `all` to **15,225** on `adjusted` (about **16.4% lower MAE**). The same-week-last-year baseline changed from **25,072** to **17,008**, illustrating its sensitivity to an unusually large historical week.

### Performance by period (random forest, seed 42)

| Historical series | Jan–Apr (13 weeks) | May–Aug (18 weeks) | Sep–Nov (13 weeks) |
|---|---:|---:|---:|
| `all` | 21,627 | 13,121 | 20,914 |
| `adjusted` | 12,121 | 11,543 | 22,437 |

Most of the adjusted-series improvement occurred in January–April. In September–November the adjusted series performed **worse** than `all` in the seed-42 experiment. Looking only at the overall MAE would hide that difference.

## 5. Uncertainty and model selection

A **four-week moving-block bootstrap** was used to examine paired differences across test weeks. For adjusted random forest (seed 42) versus the four-week moving average, the estimated mean improvement was **872 units**, with a **95% interval of −2,313 to +3,843 units**. Because this interval includes zero, it does not establish reliable superiority over the moving-average baseline.

Against the previous-week baseline, adjusted random forest was the only tested comparison whose bootstrap interval excluded zero (**376 to 8,297 units**).

The project compared **15 combinations** of forecasting methods and historical-demand variants on the same 44 weeks. Selecting the best observed combination afterward risks overstating its performance. So I treat these as exploratory results, not proof that one model is always best.

## 6. Software testing and reproducibility checks

There are **43 automated tests**: 23 for the warehouse and 20 for forecasting behaviour. They cover row counts, unique keys, relationships, missing weeks, cancellation matching and past-only feature construction.

The standard run reports **42 passed, 1 skipped**; the optional slow rebuild test can be enabled to run all **43 tests**. I also rebuilt the warehouse twice from the same input and compared row counts and aggregate checksums; the results matched. The tests help me catch mistakes in the code, but they cannot tell me for certain what every unusual transaction meant in the original business.

See [Run locally](setup.md) for the test commands.

## 7. Dashboard

The Streamlit application contains four sidebar pages: **Overview**, **Data Quality**, **Forecast Results**, and **Stability and Limitations**. Additional views are available in the repository screenshots:

![Extreme invoices](images/2_data_quality.png)

![Forecast comparison](images/2_forecast_results.png)

![Period comparisons](images/2_stability_and_limitations.png)

## 8. Limitations and next steps

- Only 44 test weeks from one historical retailer were evaluated.
- Unusually large orders may be genuine wholesale transactions; the source does not provide enough context to resolve every case.
- Cancellation matching uses a time-window heuristic.
- The short history limits evaluation of the same-week-last-year method.
- The 15 method/variant combinations were explored on the same evaluation period, without a separate final holdout.
- The dataset ends in 2011 and is not representative of a live POS deployment.

With additional data, I would test across retailers, reserve a final untouched evaluation period, and consider product-level forecasts. For this project, I focused on explaining my assumptions, avoiding future-data leakage, and being careful about what the results actually show.

**Source:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Follow the source's licence and citation information.
