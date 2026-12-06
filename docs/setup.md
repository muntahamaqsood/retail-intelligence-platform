# Run Retail Intelligence Platform locally

This guide covers setting up the project, rebuilding its data, running the tests, and opening the dashboard. The repository doesn’t include the original workbook or the generated warehouse, so you’ll need to download the workbook and create the project data on your computer.

## 1. What you’ll need

I developed and tested the project with **Python 3.15.2**. Other Python versions haven’t been verified.

Download the [UCI Online Retail II workbook](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and save it here:

```text
data/raw/online_retail_II.xlsx
```

Use the dataset according to UCI’s licence and citation information.

## 2. Set up Python

From the project folder, create a virtual environment:

```sh
python -m venv .venv
```

In Windows PowerShell, activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use:

```sh
source .venv/bin/activate
```

Then install the project dependencies:

```sh
python -m pip install -r requirements.txt
```

## 3. Build the data and run the forecasts

Run these commands from the project folder, in order:

```sh
python check_forecasting.py
python review_classification.py
python src/build_warehouse.py
python src/prepare_forecasting.py
python src/evaluate_forecasting.py
python src/analyze_stability.py
```

These commands create intermediate files, the DuckDB warehouse, and forecast evaluation outputs on your computer. The commands are written for an activated environment. I tested the setup on Windows. I haven’t verified it on macOS or Linux.

## 4. Run the tests

The synthetic tests use sample data, so they can run without the workbook or generated warehouse. I ran them and got **18 passing tests**:

```sh
python -m pytest tests/test_logic_synthetic.py -v
```

To run all tests, use:

```sh
python -m pytest tests -v
```

The other **43 tests** cover the warehouse and forecasting workflows and need the project data. Before I added the synthetic tests, a standard run of those tests reported **42 passed and 1 skipped**.

One test rebuilds the warehouse. To include it on Windows PowerShell, run:

```powershell
$env:RETAIL_TEST_REBUILD = "1"
python -m pytest tests -v
Remove-Item Env:\RETAIL_TEST_REBUILD
```

Before I added the synthetic tests, that run reported **43 passed**.

## 5. Open the dashboard

From the project folder, start Streamlit:

```sh
python -m streamlit run app/dashboard.py
```

The dashboard has four pages: Overview, Data Quality, Forecast Results, and Stability and Limitations.

## 6. Main project files

```text
app/dashboard.py           Streamlit dashboard
src/                       Data pipeline, warehouse, forecasting and analysis scripts
check_forecasting.py       Forecasting checks
review_classification.py   Transaction classification review
tests/                     Warehouse and forecasting tests
reports/                   Evaluation tables and stability outputs
docs/images/               Dashboard screenshots
requirements.txt           Python dependencies
```

If a command fails, check that you’re running it from the project folder and that the workbook is saved with the expected filename.

[Back to project overview](../README.md) · [Technical analysis](technical_analysis.md)