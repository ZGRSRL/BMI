# Default Configuration and Metric Definitions

DEFAULT_TARGET_METRIC = "UEÇM (MWh)"
REQUIRED_COLUMNS = ["Tarih", "Saat"] # Minimum to build timestamp
# Other expected columns: "UEÇM (MWh)", "PTF", "GÖP Alış Miktarı"

# Data Cleaning Defaults
NUMERIC_COLUMNS = ["UEÇM (MWh)", "PTF", "GÖP Alış Miktarı"]

# Forecasting Defaults
DEFAULT_HORIZON = 24
SEASONAL_PERIOD = 168 # Weekly seasonality for hourly data

# Anomaly Detection
DEFAULT_Z_THRESH = 3.0
ROLLING_WINDOW = 24

# Clustering
DEFAULT_K = 4

# Column Renaming / Normalization Map (Optional, for robustness)
# Maps lowercased stripped column names to standard names
COLUMN_MAPPING = {
    "tarih": "Tarih",
    "saat": "Saat",
    "ueçm": "UEÇM (MWh)",
    "uecm": "UEÇM (MWh)",
    "ueçm (mwh)": "UEÇM (MWh)",
    "ptf": "PTF",
    "göp alış miktarı": "GÖP Alış Miktarı",
    "gop alis miktari": "GÖP Alış Miktarı"
}
