import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Set style for consistency
plt.style.use('bmh') # Clean aesthetic

def plot_time_series(df, col, title="Time Series"):
    if 'timestamp' not in df.columns or col not in df.columns:
        return None
        
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df['timestamp'], df[col], label=col, linewidth=1, color='#2980b9')
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel(col)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    plt.tight_layout()
    return fig

def plot_cluster_profile(df, target_col):
    """
    Plots average daily profile per cluster.
    """
    if 'cluster' not in df.columns or 'hour' not in df.columns:
        return None
        
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Group by cluster and hour
    profiles = df.groupby(['cluster', 'hour'])[target_col].mean().reset_index()
    
    for c in profiles['cluster'].unique():
        if c == -1: continue # skip noise if any
        subset = profiles[profiles['cluster'] == c]
        ax.plot(subset['hour'], subset[target_col], label=f'Cluster {c}', marker='o', markersize=3)
        
    ax.set_title("Average Daily Profile by Cluster")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel(f"Avg {target_col}")
    ax.legend()
    ax.grid(True, alpha=0.5)
    plt.tight_layout()
    return fig

def plot_anomalies(df, target_col):
    if 'timestamp' not in df.columns or 'is_anomaly' not in df.columns:
        return None
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Plot last N points to avoid cluttered chart if data is huge
    # Or just plot all
    ax.plot(df['timestamp'], df[target_col], label='Normal', color='#95a5a6', linewidth=0.5, alpha=0.7)
    
    anomalies = df[df['is_anomaly']]
    if not anomalies.empty:
        ax.scatter(anomalies['timestamp'], anomalies[target_col], color='#e74c3c', s=30, label='Anomaly', zorder=5)
    
    ax.set_title(f"Anomaly Detection: {target_col}")
    ax.legend()
    plt.tight_layout()
    return fig

def plot_forecast(history_series, forecast_series, title="Forecast"):
    """
    history_series: pd.Series with DateTime index
    forecast_series: pd.Series with DateTime index
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Show last 7 days of history
    if len(history_series) > 168:
        history_plot = history_series.tail(168)
    else:
        history_plot = history_series
        
    ax.plot(history_plot.index, history_plot.values, label='History (Last 7 Days)', color='#34495e')
    
    if forecast_series is not None and not forecast_series.empty:
        ax.plot(forecast_series.index, forecast_series.values, label='Forecast', color='#2ecc71', linestyle='--', linewidth=2)
    
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    return fig
