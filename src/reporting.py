import os
import json
import pandas as pd
from datetime import datetime
from jinja2 import Environment, FileSystemLoader
import matplotlib.pyplot as plt

def generate_report(
    dq_metrics: dict,
    missing_hours_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_metrics: dict,
    figs: dict,
    report_meta: dict
):
    """
    Generates a report folder with HTML, CSVs, and Images.
    
    dq_metrics: dict of data quality checks
    missing_hours_df: df
    anomalies_df: df
    forecast_df: df (index=time, value=pred)
    forecast_metrics: dict (MAE, RMSE etc)
    figs: dict of {filename: matplotlib_figure}
    report_meta: dict with 'model', 'horizon', etc.
    """
    
    # 1. Create Directory
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M")
    base_dir = "reports"
    report_dir = os.path.join(base_dir, f"run_{timestamp_str}")
    
    os.makedirs(report_dir, exist_ok=True)
    
    # 2. Save CSVs
    if not anomalies_df.empty:
        anomalies_df.to_csv(os.path.join(report_dir, "anomalies.csv"))
        
    if not forecast_df.empty:
        forecast_df.to_csv(os.path.join(report_dir, "forecast.csv"))
        
    if not missing_hours_df.empty:
        missing_hours_df.to_csv(os.path.join(report_dir, "missing_hours.csv"))
        
    # 3. Save Metrics as JSON
    full_metrics = {
        "dq": dq_metrics,
        "forecast": forecast_metrics,
        "meta": report_meta
    }
    with open(os.path.join(report_dir, "metrics.json"), "w", encoding='utf-8') as f:
        json.dump(full_metrics, f, indent=4, default=str)
        
    # 4. Save Images
    saved_images = []
    for fname, fig in figs.items():
        if fig:
            path = os.path.join(report_dir, fname)
            try:
                fig.savefig(path, bbox_inches='tight')
                saved_images.append(fname)
            except Exception as e:
                print(f"Error saving image {fname}: {e}")
                
    # 5. Generate HTML
    env = Environment(loader=FileSystemLoader("templates"))
    try:
        template = env.get_template("report.html")
        
        html_content = template.render(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            dq_metrics=dq_metrics,
            missing_hours_count=len(missing_hours_df),
            anomaly_count=len(anomalies_df),
            forecast_model=report_meta.get('model', 'Unknown'),
            horizon=report_meta.get('horizon', 0),
            forecast_metrics=forecast_metrics,
            images=saved_images
        )
        
        with open(os.path.join(report_dir, "report.html"), "w", encoding='utf-8') as f:
            f.write(html_content)
            
        return report_dir
        
    except Exception as e:
        print(f"Error generating HTML: {e}")
        return report_dir # Return dir even if HTML fails
