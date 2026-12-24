# Industrial Energy Consumption Forecasting

A Python-based industrial energy forecasting and analytics project.

## Objectives
- Forecast hourly electricity consumption.
- Predict peak power demand.
- Analyze equipment-level energy usage.
- Detect abnormal energy consumption.
- Estimate electricity costs.
- Compare ARIMA, ETS, LightGBM and Chronos.
- Evaluate models using rolling-origin backtesting.

## Technology
Python, Pandas, PySpark, Databricks, ARIMA, ETS, LightGBM, Chronos, Git and GitHub Actions.

## Setup
Install dependencies:
pip install -e ".[dev]"

Run tests:
pytest -v

Run linting:
ruff check src tests
