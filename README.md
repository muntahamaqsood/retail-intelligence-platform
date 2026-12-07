# Retail Intelligence Platform

*From retail transactions to weekly demand forecasts*

[▶ Watch the project demo](https://drive.google.com/file/d/1-0_MSiLv0q6dbv6L5yguc2niVwPvhmGG/view?usp=sharing)

## Why I built it

I work on retail software, mainly on features related to transactions and payments. That made me curious about the sales data behind those transactions and whether it could help estimate demand in the weeks ahead.

I built this project to explore that question and get more experience with data engineering and machine learning. I used the public [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii), prepared the transactions in DuckDB, compared forecasting methods, and built a Streamlit dashboard to review the results.

The dataset is from a UK online retailer, not a point-of-sale system. The forecasts were tested on historical data. They are not live predictions.

![Retail Intelligence Platform dashboard overview](docs/images/overview.png)

## What I built

- **Data pipeline:** Combined two Excel worksheets and removed 22,523 overlapping rows. I kept cancellation and unusual-order records flagged so I could check how they affected demand.
- **DuckDB warehouse:** Organised the transactions into a sales fact table and date, product, and customer dimensions.
- **Weekly forecasts:** Compared three baselines, linear regression, and random forest over 44 test weeks in 2011.
- **Stability checks:** Compared different versions of historical demand, random forest seeds, and periods of the year. I also estimated uncertainty in the model comparisons.
- **Streamlit dashboard:** Built pages for the overview, data quality, forecast results, and stability and limitations.
- **Automated tests:** Added 18 tests using synthetic data that run without the workbook or generated warehouse. Another 43 tests cover the warehouse and forecasting workflows and need the project data.

## How it works

```mermaid
flowchart LR
    A["Online Retail II<br/>two Excel worksheets"] --> B["Merge and remove<br/>cross-sheet overlap"]
    B --> C["Classify transactions<br/>and flag anomalies"]
    C --> D[("DuckDB warehouse")]
    D --> E["Weekly demand<br/>and forecast inputs"]
    E --> F["Walk-forward evaluation<br/>5 methods, 3 variants"]
    F --> G["Stability checks"]
    D --> H["Streamlit dashboard"]
    F --> H
    G --> H
```

## Decisions I had to make

One of my first stock-code rules was too broad and excluded 126 valid sale lines. I narrowed the rule, recovered those lines, and added a regression test for the cases that revealed the mistake.

For each test week, I built sales lags and rolling averages from earlier weeks and trained the models using the history available up to that point. I estimated the retailer’s usual trading weekdays from sales across the full dataset, including the test period. That means the trading-schedule feature uses some information from later weeks. A stricter backtest would estimate the schedule from the training period or use an independent calendar. I explain this limitation in the [technical analysis](docs/technical_analysis.md).

I also found two invoices with the same product lines, quantities, and prices. Their customers and dates were different, so I treated one as a possible duplicate to investigate, not a confirmed duplicate.

## What I found

| Forecast method | Original history MAE | Adjusted history MAE |
|---|---:|---:|
| Four-week moving average | 15,805 | 15,805 |
| Random forest, mean across five seeds | 18,218 | **15,225** |

*MAE is mean absolute error in weekly units. Lower is better. The adjusted history excludes seven unusually large invoices from 2010. The actual totals for the 44 test weeks in 2011 are the same in both columns.*

The adjusted history lowered the random forest’s five-seed average error by about 16.4%. The four-week moving average was still competitive. My uncertainty check did not show that random forest reliably beat it.

Most of the random forest improvement came in early 2011. In September to November, the adjusted-history model did worse in the seed-42 comparison. That difference is easy to miss if you look only at the overall average.

These results cover one retailer and 44 historical test weeks. They are useful for exploring the data and forecasting choices, but they don’t show how the system would perform in a live retail operation.

## Dashboard

![Data quality page](docs/images/1_data_quality.png)

![Forecast results page](docs/images/1_forecast_results.png)

## Documentation

- [Technical analysis](docs/technical_analysis.md) covers the data decisions, full results, uncertainty, and limitations.
- [Run locally](docs/setup.md) explains how to download the dataset, build the project data, run tests, and open the dashboard.

**Dataset:** [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Download the dataset separately and follow UCI’s licence and citation information.
