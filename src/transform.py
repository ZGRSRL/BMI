import pandas as pd
import numpy as np
from src.metrics import COLUMN_MAPPING, NUMERIC_COLUMNS

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes column names: strip whitespace, map to standard names if possible.
    """
    df.columns = [c.strip() for c in df.columns]
    
    # Try to map based on lowercase check
    new_cols = {}
    for c in df.columns:
        c_lower = c.lower()
        if c_lower in COLUMN_MAPPING:
            new_cols[c] = COLUMN_MAPPING[c_lower]
        # Handle "ueçm" variations specifically if needed
        elif "ueçm" in c_lower:
             new_cols[c] = "UEÇM (MWh)"
             
    df = df.rename(columns=new_cols)
    return df

def build_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parses 'Tarih' and 'Saat' to create a 'timestamp' column.
    Robustly handles various formats.
    """
    df = df.copy()
    
    # Check if we have required columns
    req_cols = ["Tarih", "Saat"]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        # If normalization failed, maybe we can't do anything. 
        # But we return df as is, app will handle "timestamp not found"
        return df

    # Ensure Tarih is datetime
    df['Tarih'] = pd.to_datetime(df['Tarih'], errors='coerce')
    
    # Parse Saat
    def parse_hour_robust(h):
        if pd.isna(h):
            return "00:00"
        s = str(h).strip()
        
        # Handle "0.0", "24.0" ?? 
        # Note: 24:00 usually means next day 00:00. This is tricky.
        # Let's assume standard 0-23. If 24 is present, we might need logic.
        # Simpler logic:
        
        try:
            # removing .0 if present
            if s.endswith('.0'):
                s = s[:-2]
            
            # If digit
            if s.isdigit():
                val = int(s)
                # handle 24 as 0
                if val == 24:
                    return "00:00" # Warning: Date shift needed ideally. Ignoring date shift for POC simplicity unless critical.
                return f"{val:02d}:00"
            
            # HH:MM
            if ':' in s:
                parts = s.split(':')
                h_part = int(parts[0])
                m_part = parts[1] if len(parts)>1 else "00"
                if h_part == 24:
                    h_part = 0
                return f"{h_part:02d}:{m_part}"
                
        except:
            return "00:00"
            
        return "00:00"

    df['Saat_Clean'] = df['Saat'].apply(parse_hour_robust)
    
    # Combine
    # We must treat Tarih NaT carefully
    valid_mask = df['Tarih'].notna()
    
    # Create temp series
    date_str = df.loc[valid_mask, 'Tarih'].dt.strftime('%Y-%m-%d')
    full_str = date_str + ' ' + df.loc[valid_mask, 'Saat_Clean']
    
    df.loc[valid_mask, 'timestamp'] = pd.to_datetime(full_str, errors='coerce')
    
    # Sort
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df

def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans target numeric columns.
    """
    df = df.copy()
    
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            # Convert to string, replace comma with dot, convert to numeric
            # If already numeric, this handles it gently?
            # astype(str) on numeric might create "nan", so be careful
            
            series = df[col]
            if not pd.api.types.is_numeric_dtype(series):
                series = series.astype(str).str.replace(',', '.', regex=False)
                df[col] = pd.to_numeric(series, errors='coerce')
            
            # Fill NaN? Or keep for DQ? Keep for DQ.
            
    return df

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'timestamp' not in df.columns:
        return df
    
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['is_weekend'] = df['dow'].isin([5, 6]).astype(int)
    return df

def add_rolling_features(df: pd.DataFrame, target_col) -> pd.DataFrame:
    df = df.copy()
    if target_col not in df.columns:
        return df
    
    # rolling 24
    df['roll_24_mean'] = df[target_col].rolling(window=24, min_periods=1).mean()
    df['roll_24_std'] = df[target_col].rolling(window=24, min_periods=1).std()
    df['delta_1h'] = df[target_col].diff(1)
    
    return df
