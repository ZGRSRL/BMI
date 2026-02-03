import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import traceback

def calculate_metrics(y_true, y_pred):
    """
    Calculates MAE, RMSE, MAPE.
    """
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if not mask.any():
        return {"MAE": None, "RMSE": None, "MAPE": None}
        
    yt = y_true[mask]
    yp = y_pred[mask]
    
    # Avoid MAPE issues with 0
    # If yt has 0, MAPE is infinity.
    # We can handle or just let it be. 
    
    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    try:
        mape = mean_absolute_percentage_error(yt, yp)
    except:
        mape = None
    
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4) if mape is not None else "N/A"
    }

def seasonal_naive(df: pd.DataFrame, target_col, horizon=24, seasonal_period=168):
    """
    Robust Seasonal Naive.
    Returns pd.Series with index corresponding to specific future horizon?
    Or just values.
    """
    if target_col not in df.columns:
        return pd.Series([np.nan]*horizon)
        
    values = df[target_col].values
    if len(values) < seasonal_period:
        # Not enough history
        return pd.Series([np.nan]*horizon)
        
    preds = []
    # Logic: Forecast(T+h) = Actual(T+h-Season)
    # We take the last 'seasonal_period' values and repeat them if horizon < seasonal_period
    # If horizon > seasonal_period, we wrap around.
    
    history_window = values[-seasonal_period:]
    
    for h in range(horizon):
        # index in history_window
        # h=0 -> corresponds to T+1. We want T+1 - 168.
        # This is history_window[0] if horizon <= 168
        idx = h % seasonal_period
        preds.append(history_window[idx])
        
    return pd.Series(preds)

def sarimax_forecast(df: pd.DataFrame, target_col, horizon=24):
    """
    Attempts SARIMAX. Returns (train, test, preds).
    If fails, returns (None, None, fallback_preds) with warning in logs?
    """
    if target_col not in df.columns or 'timestamp' not in df.columns:
        return None, None, None
        
    # Prepare data
    temp = df.dropna(subset=[target_col, 'timestamp']).set_index('timestamp')[[target_col]].copy()
    temp = temp.asfreq('H')
    temp = temp.ffill() # Basic imputation
    
    try:
        if len(temp) < 72: # minimal data
             raise ValueError("Not enough data for SARIMAX")

        # Limit training data to speed up if very long? 
        # Last 4 weeks = 672 hours
        train_slice = temp.iloc[-672:] if len(temp) > 672 else temp

        model = SARIMAX(train_slice[target_col], 
                        order=(1, 1, 1), 
                        seasonal_order=(1, 1, 1, 24), # Daily season for speed, 168 is too slow
                        enforce_stationarity=False,
                        enforce_invertibility=False)
        
        results = model.fit(disp=False, low_memory=True)
        pred_res = results.get_forecast(steps=horizon)
        preds = pred_res.predicted_mean
        
        return train_slice[target_col], None, preds
        
    except Exception as e:
        print(f"SARIMAX Failed: {e}")
        # Fallback to naive
        fallback = seasonal_naive(df, target_col, horizon=horizon)
        # Use simple index if possible?
        return temp[target_col], None, fallback
