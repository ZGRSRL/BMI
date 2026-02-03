# Energy Data Analysis Tool

A production-ready POC for analyzing hourly energy data, detecting anomalies, and forecasting.

## Features
- **Robust Data Pipeline**: Handles messy Excel inputs (0.0, 00:00, commas).
- **Automated Analysis**:
  - Data Quality Checks
  - Pattern Clustering (K-Means)
  - Anomaly Detection (Z-Score)
  - Forecasting (Seasonal Naive + SARIMAX with Fallback)
- **Reporting**: One-click generation of HTML reports, CSV data, and plots.

## Installation

1. Create Environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install Dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage

1. Run the App:
   ```powershell
   streamlit run app.py
   ```
2. Upload Excel file.
3. Use the **Export** tab to generate a full report package in `reports/`.

## Report Structure
Created in `reports/run_YYYYMMDD_HHMM/`:
- `report.html`: Visual summary.
- `anomalies.csv`: Top 50 anomalies.
- `forecast.csv`: Future values.
- `missing_hours.csv`: Detected gaps.
- `*.png`: Clean visual exports.
