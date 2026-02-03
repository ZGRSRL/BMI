import pandas as pd

def dq_checks(df: pd.DataFrame) -> dict:
    """
    Performs data quality checks.
    """
    results = {}
    
    results['total_rows'] = len(df)
    
    if 'timestamp' in df.columns:
        # Drop NaT timestamps for analysis
        valid_ts = df['timestamp'].dropna()
        if not valid_ts.empty:
            results['start_date'] = valid_ts.min().strftime('%Y-%m-%d %H:%M')
            results['end_date'] = valid_ts.max().strftime('%Y-%m-%d %H:%M')
            
            # Check duplicates (User rule: report, do not drop)
            dupes = df['timestamp'].duplicated().sum()
            results['duplicate_timestamps_count'] = int(dupes)
            
            # Check hourly continuity
            df_sorted = df.dropna(subset=['timestamp']).sort_values('timestamp')
            diffs = df_sorted['timestamp'].diff().dropna()
            
            # count how many are exactly 1 hour
            one_hour = pd.Timedelta(hours=1)
            # Use total_seconds to be robust against slight mismatches if any, though diff should be exact
            hourly_count = (diffs == one_hour).sum()
            total_intervals = len(diffs)
            
            if total_intervals > 0:
                results['hourly_ratio'] = float(hourly_count / total_intervals)
            else:
                results['hourly_ratio'] = 0.0
        else:
            results['start_date'] = None
            results['end_date'] = None
            results['duplicate_timestamps_count'] = 0
            results['hourly_ratio'] = 0.0
            
    if 'PTF' in df.columns:
        results['zero_ptf_count'] = int((df['PTF'] == 0).sum())
        
    target = 'UEÇM (MWh)'
    if target in df.columns:
        results['negative_uecm_count'] = int((df[target] < 0).sum())
        results['missing_uecm_count'] = int(df[target].isna().sum())
        
    return results

def missing_hours(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies missing hours within the range of data.
    """
    if 'timestamp' not in df.columns or df.empty:
        return pd.DataFrame()
        
    valid_ts = df['timestamp'].dropna()
    if valid_ts.empty:
        return pd.DataFrame()
        
    start = valid_ts.min()
    end = valid_ts.max()
    
    # Round start/end to nearest hour to ensure clean range?
    # Or just floor/ceil.
    # Let's trust the data is roughly hourly aligned.
    
    full_range = pd.date_range(start, end, freq='H')
    
    # Find timestamps in full_range that are NOT in df['timestamp']
    existing = set(valid_ts)
    missing = [ts for ts in full_range if ts not in existing]
    
    return pd.DataFrame({'missing_timestamp': missing})
