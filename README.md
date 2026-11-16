# Retail Intelligence Platform

**From retail transactions to weekly demand forecasts**

I built this project to learn how data engineering and machine learning can be used together to understand retail demand. Starting with more than one million transaction records, I cleaned the data, organised it in a DuckDB warehouse, tested several forecasting methods and built a Streamlit dashboard to explore the results.

The project uses the public [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii), covering a UK-based online retailer from December 2009 to December 2011. **All forecasts are historical backtests, not live predictions.** Although my motivation comes from working on retail software, this dataset is from e-commerce rather than a point-of-sale system.

### Dashboard overview

![Dashboard overview](docs/images/overview.png)

## Why I chose this project

Working on retail applications made me curious about what happens to transaction data after a sale is recorded. I wanted to go beyond building software that handles transactions and try using that data to answer a business question: **how accurately can we estimate demand for the coming week?**

I initially expected forecasting to be the main challenge. But while exploring the dataset, I found overlapping exports, cancellations, missing customer IDs and a few exceptionally large orders. These records could change the weekly totals considerably. I decided to investigate them rather than simply remove everything unusual.

That became an important part of the project: understanding the data, recording the assumptions I made and checking whether those decisions affected the forecast results.

## What I built

- **Data preparation:** Combined two Excel worksheets, identified their overlap and flagged records that needed special handling.

- **Data warehouse:** Created a DuckDB star schema with transaction facts and date, product and customer dimensions.

- **Weekly forecasting dataset:** Built historical demand series and features that use only information available before each forecast week.

- **Forecast evaluation:** Compared three simple baselines with linear regression and random forest using expanding-window testing.

- **Stability checks:** Tested how sensitive the findings were to unusual invoices, different random seeds and different parts of 2011.

- **Dashboard:** Built four Streamlit dashboard pages covering the data, cleaning decisions, forecast results and limitations.

## Project at a glance

| Measure | Result |
|---|---:|
| Original transaction rows | 1,067,371 |
| Duplicate rows removed from overlapping worksheets | 22,523 |
| Rows retained in the warehouse | 1,044,848 |
| Stock codes | 5,304 |
| Identified customers | 5,942 |
| Data period | 1 Dec 2009 – 9 Dec 2011 |
| Forecast evaluation | 44 weeks in 2011 |
| Automated tests | 43 passing |

## How the project works
```mermaid
flowchart LR

    A["Online Retail II<br/>two Excel worksheets"] --> B["Merge and remove<br/>cross-sheet duplicates"]

    B --> C["Flag cancellations,<br/>invalid lines and unusual orders"]

    C --> D[("DuckDB warehouse<br/>facts and dimensions")]

    D --> E["Weekly demand and<br/>past-only features"]

    E --> F["Walk-forward forecasting<br/>5 methods, 3 variants"]

    F --> G["Stability checks"]

    D --> H["Streamlit dashboard"]

    F --> H

    G --> H
```

The warehouse keeps the deduplicated transactions and their quality flags in `stg_transactions`. `fact_sales` connects invoice lines to `dim_date`, `dim_product` and `dim_customer`. Missing customer IDs are represented by customer `0`, so their sales are not discarded. The `v_weekly_demand` view provides the weekly series used for analysis.

## Cleaning the data: decisions I had to make

I tried to avoid deleting records just because they looked unusual. Where possible, I retained them in the warehouse with flags and made exclusions only when constructing the forecasting target or a particular experiment.

| Issue | What I found | How I handled it |
|---|---|---|
| Overlapping worksheets | 22,523 duplicate rows across the two sheets | Removed the overlapping copies while preserving repeated lines within a sheet |
| Cancellations | 19,165 cancellation lines | Kept and flagged them; they do not count as positive demand |
| Nonpositive quantity or price | 22,557 lines with quantity ≤ 0; 6,029 with price ≤ 0 | Flagged and excluded them from valid-sale demand |
| Administrative stock codes | 5,831 lines | Used an explicit code list rather than treating every unusual-looking code as invalid |
| Missing customer IDs | 235,287 lines | Kept their sales using customer ID `0` |
| Matched order/cancellation lines | 1,344 candidate pairs within 24 hours | Excluded the matched positive order lines from demand; retained the records and match information |
| Very large invoices | Seven invoices met the experiment's threshold: at least 25% of a week's units **and** at least 10,000 units | Compared forecasts with and without these invoices in the training data |
| Two suspiciously similar invoices | Invoices `518505` and `524174` had the same 45 product lines, quantities and prices | Investigated them as a possible duplicate, but did not claim the duplication was proven |
| Missing weeks | Weeks starting 28 Dec 2009 and 27 Dec 2010 had no recorded sales | Left them missing instead of treating them as zero-demand weeks |
| Incomplete final week | Data stops on 9 Dec 2011 | Excluded the partial week from modelling |

I also checked whether invoices contained transactions from multiple calendar weeks, since that could affect the extreme-order calculation. None of the 39,400 demand-target invoices spanned more than one week, so each invoice's weekly share was calculated consistently for this dataset.

One mistake I caught during development was an overly broad stock-code rule. It classified some real products as administrative records. After correcting it, **126 sale lines were recovered**, and I added a regression test to protect that behaviour.

I also checked the cancellation-matching rule with 6-hour, 24-hour and 72-hour windows. They produced **1,237**, **1,344** and **1,764** matched pairs respectively. Relative to the 24-hour version, the largest difference in a weekly total was **1.93%**. I kept 24 hours as a reasonable working rule, not as proof that every pair is correct.

The large invoices deserve similar caution. For example, invoices `518505` and `524174` each contain **87,167 units** across the same **45 lines**, with a total of **£11,880.84**, but they have different customers and dates. The source data cannot tell me whether one was copied or whether both were genuine orders.

## Forecasting approach

I predicted **total units sold per week**, using only past information to build the model inputs. The features include recent weekly demand, a four-week rolling average, calendar information and expected trading days. I did **not** use the number of trading days actually observed in the week being predicted, because that would give the model information from the future.

I evaluated five methods:

1. Previous week's demand

2. Four-week moving average

3. Same week in the previous year

4. Linear regression

5. Random forest

For the machine-learning models, I used **expanding-window walk-forward evaluation**. In simple terms, I trained on earlier weeks, predicted the next test week, added that week to the available history and repeated the process. This gave me **44 test weeks in 2011** without randomly mixing past and future records.

I also compared three versions of the weekly demand data:

- `all`: all valid demand-target invoices

- `adjusted`:seven exceptionally large invoices from 2010 removed from the weekly demand series

- `excl_dup`: the later suspected duplicate invoice (`524174`) removed from the weekly demand series

All seven flagged invoices were from 2010, so removing them did not change the actual demand in the 44 evaluation weeks of 2011. However, the historical demand values used by the models and the same-week-last-year baseline did change. I kept the 2011 actual demand unchanged so I could compare the forecasts fairly.

## What the results showed

**Mean absolute error (MAE)** tells us roughly how many units a method's weekly forecasts missed by, on average. **Lower is better.**

| Method | `all` | `adjusted` | `excl_dup` |
|---|---:|---:|---:|
| Previous week | 19,277 | 19,277 | 19,277 |
| Four-week moving average | **15,805** | **15,805** | **15,805** |
| Same week last year | 25,072 | 17,008 | 23,091 |
| Linear regression | 17,685 | 16,894 | 16,655 |
| Random forest, seed 42 | 17,937 | 14,933 | 18,111 |
| Random forest, five-seed average ± SD | 18,218 ± 300 | **15,225 ± 183** | 18,297 ± 391 |

**Table note:** Bold highlights the lowest MAE in each column when comparing the baselines and linear regression with the five-seed random forest average (rather than its best single-seed result).

The result that stood out to me was how competitive the **four-week moving average** remained. It achieved an MAE of **15,805 units**, and the uncertainty checks did not establish that any machine-learning model was consistently better.

Removing seven unusually large invoices from the training data improved random forest's average MAE from **18,218 to 15,225** across five random seeds, about **16.4% lower**. But most of the improvement occurred in **January–April 2011**. In the September–November period, the adjusted random forest was slightly worse than the version trained on all invoices in the seed-42 run.

| Random forest, seed 42 | Jan–Apr (13 weeks) | May–Aug (18 weeks) | Sep–Nov (13 weeks) |
|---|---:|---:|---:|
| `all` | 21,627 | 13,121 | 20,914 |
| `adjusted` | 12,121 | 11,543 | 22,437 |

The seasonal baseline also changed a lot after removing the large invoices: its MAE fell from **25,072 to 17,008**. This showed me how easily an unusually large historical week can distort a method that simply copies last year's demand.

### How confident am I in these differences?

I used a **four-week moving-block bootstrap** to estimate how much the comparisons might change if the evaluated weeks were different. For adjusted random forest versus the four-week moving average, the seed-42 mean improvement was **872 units**, but the estimated 95% interval ran from **−2,313 to +3,843**. Because that interval crosses zero, the evidence does not clearly favour random forest.

The adjusted random forest's comparison with the **previous-week baseline** was the only tested comparison whose bootstrap interval excluded zero (**376 to 8,297 units**).

These are exploratory results, not a claim that one model is universally best. I compared **15 combinations of methods and training-data variants** on the same 44 weeks, so choosing the best result afterward can make it look stronger than it really is.

## Exploring the dashboard

The Streamlit app has four pages:

- **Overview:** transaction counts and the weekly demand trend, with and without flagged extreme invoices.

- **Data quality:** cleaning counts and an interactive table of unusually large invoices.

- **Forecast results:** actual demand, different methods, evaluation metrics and comparisons across data variants.

- **Stability and limitations:** bootstrap comparisons, performance by period, random-seed checks and the main limitations.

### Data quality

![Data quality: cleaning summary](docs/images/1_data_quality.png)

![Data quality: extreme invoices](docs/images/2_data_quality.png)

### Forecast results

![Forecast results: weekly predictions](docs/images/1_forecast_results.png)

![Forecast results: model comparison](docs/images/2_forecast_results.png)

### Stability and limitations

![Stability: paired comparisons](docs/images/1_stability_and_limitations.png)

![Stability: period comparisons](docs/images/2_stability_and_limitations.png)

![Stability: model limitations](docs/images/3_stability_and_limitations.png)

## Tests and reproducibility

I added **43 automated tests**: 23 for the warehouse and 20 for forecasting features. They check things such as row counts, unique keys, valid relationships, missing weeks, cancellation-pair handling and whether forecast features use only earlier data. The tests help detect implementation mistakes; they cannot prove that every unusual transaction was classified correctly.

I also tested the warehouse's **idempotence** by rebuilding it twice from the same input and comparing row counts and aggregate checksums. Both builds produced matching results.

The standard test run executes 42 tests and skips the slower rebuild test. To run all 43 tests in PowerShell:
```powershell
$env:RETAIL_TEST_REBUILD = "1"

.\.venv\Scripts\python.exe -m pytest tests -v
Remove-Item Env:\RETAIL_TEST_REBUILD
```

All 43 tests passed during the final verification.

### Requirements

- Python 3 (tested on **Python 3.15.2 on Windows**) and the packages in `requirements.txt`.

- The **Online Retail II** workbook, downloaded separately from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Please refer to the UCI page for the dataset's licence and citation information.

The raw dataset is not included in this repository. Save the workbook as `data/raw/online_retail_II.xlsx`.
```powershell
python -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run these commands **from the project root**, in order:
```powershell
.\.venv\Scripts\python.exe check_forecasting.py

.\.venv\Scripts\python.exe review_classification.py

.\.venv\Scripts\python.exe src\build_warehouse.py

.\.venv\Scripts\python.exe src\prepare_forecasting.py

.\.venv\Scripts\python.exe src\evaluate_forecasting.py

.\.venv\Scripts\python.exe src\analyze_stability.py

.\.venv\Scripts\python.exe -m pytest tests -v

.\.venv\Scripts\python.exe -m streamlit run app\dashboard.py
```

The pipeline regenerates local intermediate data and the DuckDB warehouse; those large files are not committed to GitHub.

### Repository layout
```text
app/dashboard.py         Streamlit dashboard

src/                     Data pipeline, warehouse and evaluation scripts

tests/                   Warehouse and forecasting-feature tests

reports/                 Saved figures, evaluation tables and stability results

docs/images/             Dashboard screenshots
```

## What I would improve next

This was a useful way for me to connect my software-development background with practical data engineering and machine learning. It also showed me that a more complicated model is not automatically a better one.

There are limits I would address in a larger follow-up project. I only evaluated **44 weeks from one retailer**, and some of the extreme orders may be genuine wholesale demand. The dataset ends in **2011**, and it does not represent live POS traffic. There is also too little history for a reliable seasonal feature with a large training sample.

With more data, I would test the approach across retailers, hold out a separate final evaluation period and explore product-level forecasts. For this project, I chose to document the assumptions and uncertainty rather than present an experimental forecast as a production-ready solution.

**---**

**Dataset:** [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). The source workbook must be downloaded separately; please follow the citation and licence terms on the dataset page.
