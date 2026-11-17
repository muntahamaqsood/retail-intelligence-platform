# Run Retail Intelligence Platform locally

These instructions explain how to set up and run the project locally. The raw dataset and generated DuckDB warehouse are not included in the repository, so you'll need to download the dataset and generate the outputs yourself. I haven't tested the setup from a fresh clone yet.

## 1. Requirements

- Python 3.15.2 was used during development and testing. Other Python versions have not been verified.
- Dependencies listed in `requirements.txt`
- [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) workbook, downloaded separately

Save the downloaded workbook to:

```text
data/raw/online_retail_II.xlsx
```

Use the dataset in accordance with the UCI source's licence and citation information.

## 2. Create the environment

Create a virtual environment from the repository root:

```sh
python -m venv .venv
```

Activate it in **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on **macOS/Linux**:

```sh
source .venv/bin/activate
```

Then install dependencies:

```sh
python -m pip install -r requirements.txt
```

## 3. Generate data and evaluate forecasts

Run these commands in order:

```sh
python check_forecasting.py
python review_classification.py
python src/build_warehouse.py
python src/prepare_forecasting.py
python src/evaluate_forecasting.py
python src/analyze_stability.py
```

The pipeline generates local intermediate files, a DuckDB warehouse and evaluation outputs. Large generated files should stay out of GitHub. The commands are written to work with an activated environment, but macOS/Linux compatibility has not been tested.

## 4. Run the tests

Standard test run (previously observed: **42 passed, 1 skipped**):

```sh
python -m pytest tests -v
```

To enable the optional rebuild test on Windows PowerShell (previously observed: **43 passed**):

```powershell
$env:RETAIL_TEST_REBUILD = "1"
python -m pytest tests -v
Remove-Item Env:\RETAIL_TEST_REBUILD
```

## 5. Launch the dashboard

```sh
python -m streamlit run app/dashboard.py
```

The dashboard has four sidebar pages: Overview, Data Quality, Forecast Results, and Stability and Limitations.

## 6. Repository guide

```text
app/dashboard.py           Streamlit dashboard
src/                       Data pipeline, warehouse, forecasting and analysis scripts
check_forecasting.py       Root-level forecasting check
review_classification.py   Root-level classification review
tests/                     Warehouse and forecasting tests
reports/                   Saved evaluation tables and stability outputs
docs/images/               Dashboard screenshots
requirements.txt           Python dependencies
```

If something fails, first check that you are in the project folder, the dataset has the right filename, and the required packages and generated files are present.

[Back to project overview](../README.md) · [Technical analysis](technical_analysis.md)
