import json
import os

# Common Config Cell Source
common_config_source = [
    "# ORTAK AYARLAR\n",
    "from pathlib import Path\n",
    "import sys\n",
    "import os\n",
    "\n",
    "# Proje kök dizinini path'e ekle\n",
    "sys.path.append(os.path.abspath('..'))\n",
    "\n",
    "# Dosya Yolları\n",
    "DATA_PATH = Path(\"../data/sample.xlsx\") # Excel dosya adı buraya\n",
    "REPORTS_PATH = Path(\"../reports\")\n",
    "REPORTS_PATH.mkdir(exist_ok=True)\n",
    "\n",
    "# Hedef Kolon\n",
    "TARGET_COL = \"UEÇM (MWh)\"\n",
    "print(f\"Data Path: {DATA_PATH} (Exists: {DATA_PATH.exists()})\")"
]

notebooks_data = {
    "01_data_load_and_quality.ipynb": [
        {
            "cell_type": "markdown",
            "source": [
                "# 01 - Data Load & Data Quality\n",
                "\n",
                "## Amaç\n",
                "Bu adımda:\n",
                "- **Ne yapıyoruz:** Veriyi yüklüyor, birleştiriyor ve temizliyoruz.\n",
                "- **Neyi doğruluyoruz:** Saatlik bütünlük, eksik veriler, 0 PTF ve Timestamp doğruluğu.\n",
                "- **Sonraki adım:** Temiz veriyi patern analizi için hazırlamak."
            ]
        },
        {
            "cell_type": "code",
            "source": common_config_source
        },
        {
            "cell_type": "code",
            "source": [
                "from src.io import read_energy_excel\n",
                "from src.transform import build_timestamp, clean_numeric, normalize_columns\n",
                "from src.quality import dq_checks, missing_hours\n",
                "import pandas as pd\n",
                "\n",
                "# 1. Load\n",
                "raw = read_energy_excel(DATA_PATH)\n",
                "\n",
                "# 2. Transform\n",
                "df = normalize_columns(raw)\n",
                "df = build_timestamp(df)\n",
                "df = clean_numeric(df)\n",
                "\n",
                "print(f\"Loaded {len(df)} rows\")\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "# 3. Check Quality\n",
                "dq = dq_checks(df)\n",
                "pd.DataFrame([dq]).T # Tablo olarak göster"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "# 4. Check Missing Hours\n",
                "miss = missing_hours(df)\n",
                "if not miss.empty:\n",
                "    print(f\"⚠️ Found {len(miss)} missing hours!\")\n",
                "    display(miss.head())\n",
                "else:\n",
                "    print(\"✅ No missing hours detected.\")"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "# 5. Visualize & Save\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "if 'timestamp' in df.columns and TARGET_COL in df.columns:\n",
                "    plt.figure(figsize=(14,4))\n",
                "    plt.plot(df[\"timestamp\"], df[TARGET_COL], linewidth=0.8)\n",
                "    plt.title(f\"{TARGET_COL} - Zaman Serisi\")\n",
                "    plt.xlabel(\"Tarih\")\n",
                "    plt.ylabel(\"MWh\")\n",
                "    plt.grid(True, alpha=0.3)\n",
                "    \n",
                "    # Save\n",
                "    out_path = REPORTS_PATH / \"01_timeseries.png\"\n",
                "    plt.savefig(out_path, dpi=200, bbox_inches=\"tight\")\n",
                "    print(f\"Saved plot to {out_path}\")\n",
                "    plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "# Store DF for next notebook (magic command)\n",
                "%store df"
            ]
        }
    ],
    "02_feature_engineering_and_patterns.ipynb": [
        {
            "cell_type": "markdown",
            "source": [
                "# 02 - Feature Engineering & Patterns\n",
                "\n",
                "## Amaç\n",
                "Bu adımda:\n",
                "- **Ne yapıyoruz:** Veriye zaman öznitelikleri (saat, haftasonu vb.) ekliyor ve K-Means ile paternleri kümeliyoruz.\n",
                "- **Neyi doğruluyoruz:** Tesisin farklı çalışma modlarını (Hafta içi/sonu, Gece/Gündüz).\n",
                "- **Sonraki adım:** Sapmaları (anomalileri) tespit etmek."
            ]
        },
        {
            "cell_type": "code",
            "source": common_config_source
        },
        {
            "cell_type": "code",
            "source": [
                "from src.transform import add_time_features, add_rolling_features\n",
                "from src.patterns import cluster_patterns\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "# Load DF from previous step or reload\n",
                "%store -r df\n",
                "\n",
                "# Features\n",
                "df2 = add_time_features(df)\n",
                "df2 = add_rolling_features(df2, target_col=TARGET_COL)\n",
                "\n",
                "# Clusters\n",
                "df2 = cluster_patterns(df2, k=4)\n",
                "print(\"Cluster Dağılımı:\")\n",
                "print(df2[\"cluster\"].value_counts(dropna=False))"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "# Profile Plot\n",
                "profile = (\n",
                "    df2.dropna(subset=[\"cluster\"])\n",
                "       .groupby([\"cluster\",\"hour\"])[TARGET_COL].mean()\n",
                "       .reset_index()\n",
                ")\n",
                "\n",
                "plt.figure(figsize=(14,5))\n",
                "for c in sorted(profile[\"cluster\"].unique()):\n",
                "    if c == -1: continue\n",
                "    p = profile[profile[\"cluster\"]==c]\n",
                "    plt.plot(p[\"hour\"], p[TARGET_COL], label=f\"Cluster {c}\", marker='o', markersize=4)\n",
                "\n",
                "plt.legend()\n",
                "plt.title(\"Cluster Bazlı Saatlik Ortalama Profil (Tüketim Davranışı)\")\n",
                "plt.xlabel(\"Saat (0-23)\")\n",
                "plt.ylabel(TARGET_COL)\n",
                "plt.grid(True, alpha=0.3)\n",
                "\n",
                "# Save\n",
                "out_path = REPORTS_PATH / \"02_cluster_profile.png\"\n",
                "plt.savefig(out_path, dpi=200, bbox_inches=\"tight\")\n",
                "print(f\"Saved plot to {out_path}\")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "%store df2"
            ]
        }
    ],
    "03_anomaly_detection.ipynb": [
        {
            "cell_type": "markdown",
            "source": [
                "# 03 - Anomaly Detection\n",
                "\n",
                "## Amaç\n",
                "Bu adımda:\n",
                "- **Ne yapıyoruz:** Rolling Z-Score yöntemiyle normalden sapan saatleri belirliyoruz.\n",
                "- **Neyi doğruluyoruz:** Beklenmedik ani tüketim artışları veya düşüşleri.\n",
                "- **Sonraki adım:** Gelecek tüketimi tahminlemek."
            ]
        },
        {
            "cell_type": "code",
            "source": common_config_source
        },
        {
            "cell_type": "code",
            "source": [
                "from src.patterns import detect_anomalies\n",
                "\n",
                "%store -r df2\n",
                "\n",
                "# Detect\n",
                "df3 = detect_anomalies(df2, z_thresh=3.0)\n",
                "anom = df3[df3[\"is_anomaly\"]].sort_values(\"z_score\", key=lambda s: s.abs(), ascending=False)\n",
                "\n",
                "print(f\"Toplam Anomali Sayısı: {len(anom)}\")\n",
                "display(anom[[\"timestamp\", TARGET_COL, \"z_score\", \"roll_24_mean\"]].head(10))"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "# Save Output\n",
                "csv_path = REPORTS_PATH / \"03_anomalies.csv\"\n",
                "anom.to_csv(csv_path)\n",
                "print(f\"Saved anomalies to {csv_path}\")"
            ]
        },
        {
            "cell_type": "code",
            "source": [
                "%store df3"
            ]
        }
    ],
    "04_forecast.ipynb": [
        {
            "cell_type": "markdown",
            "source": [
                "# 04 - Forecast\n",
                "\n",
                "## Amaç\n",
                "Bu adımda:\n",
                "- **Ne yapıyoruz:** Seasonal Naive ve SARIMAX modelleriyle gelecek 24 saati tahminliyoruz.\n",
                "- **Neyi doğruluyoruz:** Modelin geçmiş veriye uyumu ve gelecek öngörüsü.\n",
                "- **Sonuç:** Karar destek için hazır bir tahmin."
            ]
        },
        {
            "cell_type": "code",
            "source": common_config_source
        },
        {
            "cell_type": "code",
            "source": [
                "from src.forecast import sarimax_forecast, seasonal_naive\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "%store -r df3\n",
                "\n",
                "# Run Forecast\n",
                "# Not: df3 tüm veriyi içerir. Gerçek senaryoda son 24 saati 'test' olarak ayırabiliriz.\n",
                "# Burada production simülasyonu yapıyoruz (Gelecek 24 saat).\n",
                "\n",
                "train_data, _, pred_sarimax = sarimax_forecast(df3, target_col=TARGET_COL, horizon=24)\n",
                "pred_naive = seasonal_naive(df3, target_col=TARGET_COL, horizon=24)\n",
                "\n",
                "# Plot\n",
                "plt.figure(figsize=(14,5))\n",
                "\n",
                "# Son 7 günü gösterelim\n",
                "last_week = df3.iloc[-168:]\n",
                "plt.plot(last_week[\"timestamp\"], last_week[TARGET_COL], label=\"History (Last 7 Days)\", color=\"gray\", alpha=0.6)\n",
                "\n",
                "# Tahminler (Zaman eksenini oluşturmak gerekebilir)\n",
                "last_ts = df3[\"timestamp\"].max()\n",
                "future_dates = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=24, freq='H')\n",
                "\n",
                "plt.plot(future_dates, pred_sarimax, label=\"SARIMAX Forecast\", linestyle=\"--\", linewidth=2)\n",
                "plt.plot(future_dates, pred_naive, label=\"Seasonal Naive (Baseline)\", linestyle=\":\", linewidth=2)\n",
                "\n",
                "plt.legend()\n",
                "plt.title(\"Forecast (Next 24h)\")\n",
                "plt.grid(True, alpha=0.3)\n",
                "\n",
                "# Save\n",
                "out_path = REPORTS_PATH / \"04_forecast.png\"\n",
                "plt.savefig(out_path, dpi=200, bbox_inches=\"tight\")\n",
                "print(f\"Saved plot to {out_path}\")\n",
                "plt.show()"
            ]
        }
    ]
}

def create_notebook(filename, cells):
    nb_content = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python (energy_poc)",
                "language": "python",
                "name": "energy_poc"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.5"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    path = os.path.join("notebooks", filename)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb_content, f, indent=1)
    print(f"Created {path}")

for name, cells in notebooks_data.items():
    create_notebook(name, cells)
