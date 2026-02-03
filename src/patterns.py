import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def cluster_patterns(df: pd.DataFrame, k=4) -> pd.DataFrame:
    """
    Performs KMeans clustering on hourly energy patterns.
    """
    df = df.copy()
    
    features = ['hour', 'is_weekend', 'roll_24_mean', 'delta_1h']
    
    # Check if features exist
    for f in features:
        if f not in df.columns:
            df['cluster'] = -1
            return df
    
    # We need to dropna for clustering - KMeans doesn't handle NaNs
    data_for_clustering = df[features].dropna()
    
    if data_for_clustering.empty:
        df['cluster'] = -1
        return df
        
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_for_clustering)
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_data)
    
    # Map back to original df
    df.loc[data_for_clustering.index, 'cluster'] = clusters
    
    # Fill missing with -1
    df['cluster'] = df['cluster'].fillna(-1).astype(int)
    
    return df

def detect_anomalies(df: pd.DataFrame, z_thresh=3.0) -> pd.DataFrame:
    """
    Detects anomalies using Rolling Z-Score on UEÇM.
    """
    df = df.copy()
    target = 'UEÇM (MWh)'
    
    if target not in df.columns:
        return df

    # Ensure rolling stats exist
    if 'roll_24_mean' not in df.columns or 'roll_24_std' not in df.columns:
        return df
        
    # Calculate Z-score
    # Avoid div by zero
    std = df['roll_24_std'].replace(0, 1e-9) 
    
    df['z_score'] = (df[target] - df['roll_24_mean']) / std
    
    # Boolean flag
    df['is_anomaly'] = df['z_score'].abs() > z_thresh
    
    return df
