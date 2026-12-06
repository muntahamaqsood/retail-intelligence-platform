# Retail Intelligence Platform — Technical Analysis

This page explains how I prepared the transaction data, the decisions I made about data quality, and what I found when I tested weekly demand forecasts. The project uses historical data and is an exploration, not a deployed forecasting service. The [README](../README.md) gives a shorter overview.

## 1. Dataset and warehouse

I used the public [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii). It contains transactions from a UK e-commerce retailer between December 2009 and December 2011.

| Measure | Result |
|---|---:|
| Original rows across two worksheets | 1,067,371 |
| Overlapping rows removed between worksheets | 22,523 |
| Rows retained in the warehouse | 1,044,848 |
| Stock codes | 5,304 |
| Identified customers | 5,942 |
| Invoices included in the demand target | 39,400 |
| Forecast test weeks | 44 in 2011 |

The DuckDB warehouse has a staging table, a sales fact table, date, product and customer dimensions, and a weekly demand view. I kept the data quality flags in staging so I could review how different decisions affected the analysis. When a customer ID was missing, I kept the sale and assigned the unknown customer key, `0`.

## 2. Data quality decisions

I checked the source for overlapping exports, cancellations, invalid quantities and prices, administrative stock codes, missing customer IDs, and incomplete weeks. Here is how I handled each issue.

| Issue | What I found | What I did |
|---|---|---|
| Overlap between worksheets | 22,523 duplicate rows across the two exports | Removed the overlapping copies. I did not automatically remove identical-looking lines within a single worksheet. |
| Cancellation records | 19,165 lines | Kept and flagged them, then excluded them from positive demand. |
| Nonpositive quantities | 22,557 lines | Excluded them from valid-sale demand. |
| Nonpositive prices | 6,029 lines | Excluded them from valid-sale demand. |
| Administrative stock codes | 5,831 lines | Used an explicit code list instead of a broad pattern. |
| Missing customer IDs | 235,287 lines | Kept the sales and used the unknown customer key, `0`. |
| Possible order and cancellation matches | 1,344 pairs with a 24-hour window | Kept the records and match evidence, and excluded matched positive order lines from the demand target. |
| Missing weeks | Weeks beginning 28 Dec 2009 and 27 Dec 2010 | Left them missing rather than treating them as zero-demand weeks. |
| Incomplete final week | The source ends on 9 Dec 2011 | Left it out of the forecasting data. |

### A stock-code rule I had to fix

My first stock-code rule was too broad. It excluded 126 valid sale lines. I narrowed the rule, recovered those lines, and added a regression test for the cases that exposed the mistake.

### Cancellation matching

The number of possible order and cancellation matches changed with the time window.

| Matching window | Candidate pairs |
|---|---:|
| 6 hours | 1,237 |
| 24 hours | 1,344 |
| 72 hours | 1,764 |

Using a 24-hour window, the largest weekly-demand difference compared with the other windows was 1.93%. I kept 24 hours as a practical rule. A time-based match is still only a candidate, so it does not prove that every pair is a real cancellation.

### Unusually large invoices and a possible duplicate

I marked an invoice for review when it accounted for at least 25% of a week’s units and contained at least 10,000 units. Seven invoices met both conditions, all in 2010. I tested a version of the historical demand series with those invoices removed. Since they were all from 2010, removing them did not change the actual targets in the 44 test weeks in 2011.

Invoices `518505` and `524174` each contain the same 45 product lines, quantities and prices, totalling 87,167 units and £11,880.84. The customer IDs and dates differ. That made the later invoice, `524174`, worth investigating, but the matching lines alone do not prove it was a duplicate. I included a separate experiment that removes it from historical weekly demand.

None of the 39,400 demand-target invoices crossed a week boundary. That let me compare each large invoice with the total for its week.

I also included a [sanitised sample of the 15 largest transaction lines](../reports/largest_transactions_sanitised.csv). I removed customer IDs from this report. Invoice numbers, product codes and timestamps remain, so the rows can still be matched to the original public dataset.

## 3. Forecasting features and evaluation

The target is the total number of units sold in a week. I used earlier weekly demand, a four-week rolling average, calendar features and an estimate of expected trading days.

For the trading-day feature, I inferred the retailer’s usual weekdays from sales across the full dataset, including the evaluation period, and accounted for UK bank holidays. This means the backtest uses some information about the schedule from later weeks. In a stricter backtest, I would infer the schedule from the training period alone or use an independent trading calendar.

I compared five methods: previous week, four-week moving average, same week last year, linear regression and random forest. I tested the machine-learning models with an expanding-window walk-forward approach across 44 weeks in 2011. For each test week, the model was trained using earlier weeks only.

I compared three versions of historical demand:

- `all` includes all valid demand-target invoices.
- `adjusted` removes the seven unusually large 2010 invoices from historical weekly demand.
- `excl_dup` removes the later suspected duplicate, invoice `524174`, from historical weekly demand.

The actual demand values for the 2011 test weeks stay the same in all three versions. Only the earlier demand history used to make predictions changes.

## 4. Forecast results

MAE, or mean absolute error, is the average difference between a forecast and actual weekly sales. Lower is better. Values below are in weekly units.

| Method | `all` | `adjusted` | `excl_dup` |
|---|---:|---:|---:|
| Previous week | 19,277 | 19,277 | 19,277 |
| Four-week moving average | **15,805** | 15,805 | **15,805** |
| Same week last year | 25,072 | 17,008 | 23,091 |
| Linear regression | 17,685 | 16,894 | 16,655 |
| Random forest, seed 42 | 17,937 | 14,933 | 18,111 |
| Random forest, mean across five seeds ± SD | 18,218 ± 300 | **15,225 ± 183** | 18,297 ± 391 |

For the main random-forest comparison, I report the mean across five seeds rather than selecting the best single run. Bold marks the lowest MAE among the moving average and five-seed random-forest results.

The five-seed random-forest MAE fell from 18,218 with `all` to 15,225 with `adjusted`, about a 16.4% reduction. The same-week-last-year baseline also changed substantially, from 25,072 to 17,008. That shows how much one unusually large historical week could affect a forecast.

### Results across the year

I also looked at random forest with seed 42 across three parts of the test period.

| Historical series | Jan–Apr (13 weeks) | May–Aug (18 weeks) | Sep–Nov (13 weeks) |
|---|---:|---:|---:|
| `all` | 21,627 | 13,121 | 20,914 |
| `adjusted` | 12,121 | 11,543 | 22,437 |

Most of the improvement from `adjusted` came in January–April. In September–November, its MAE was higher than `all`. The overall average hides that change across the year.

## 5. How certain are the comparisons?

I used a four-week moving-block bootstrap to compare paired forecast errors across test weeks. For adjusted random forest with seed 42, compared with the four-week moving average, the estimated improvement was 872 units. Its 95% interval ran from −2,313 to +3,843 units. Since the interval includes zero, this comparison does not show that random forest reliably beats the moving average.

Against the previous-week baseline, adjusted random forest was the only tested comparison whose bootstrap interval excluded zero, from 376 to 8,297 units.

I tried 15 combinations of forecasting method and historical-demand version on the same 44 weeks. Choosing the best result after looking at all of them can make its performance look better than it will be on new data. I treat these comparisons as exploratory rather than proof that one method will always perform best.

## 6. Tests and reproducibility

I added 18 tests using small, made-up datasets. They check forecasting features, invoice classification, cancellation matching, error metrics and walk-forward training. I ran them with:

```sh
python -m pytest tests/test_logic_synthetic.py -v
```

All 18 passed. They run without the downloaded workbook or generated warehouse.

The repository also has 43 tests for the warehouse and forecasting workflows. Those need the project data. Before I added the synthetic tests, the standard run reported 42 passed and 1 skipped. Enabling the optional warehouse rebuild test produced 43 passed. The commands are in [Run locally](setup.md).

I also rebuilt the warehouse twice from the same input and compared row counts and aggregate checksums. They matched. Tests help me catch errors in the code, but they cannot determine with certainty what every unusual transaction meant in the original business.

## 7. Dashboard

I built four pages in the Streamlit dashboard: Overview, Data Quality, Forecast Results, and Stability and Limitations. The screenshots below show the invoice review, forecast comparison and period comparison pages.

![Extreme invoices](images/2_data_quality.png)

![Forecast comparison](images/2_forecast_results.png)

![Period comparisons](images/2_stability_and_limitations.png)

## 8. Limits and what I would do next

This analysis covers 44 test weeks from one historical retailer. The unusually large orders may be genuine wholesale transactions, and the source does not provide enough context to resolve every case. Cancellation matching depends on a time-window rule. The dataset is short for judging the same-week-last-year baseline, and I used the same evaluation period to explore 15 method and data-version combinations. I did not reserve a final untouched test period.

The data ends in 2011, so these results do not show how the forecasts would work in a live point-of-sale system. With more data, I would test across multiple retailers, keep a final period untouched until model selection is complete, and explore forecasts at product level.

**Dataset source:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Please follow UCI’s licence and citation information.
