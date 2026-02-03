import streamlit as st
import pandas as pd
import src.io as io
import src.transform as transform
import src.quality as quality
import src.patterns as patterns
import src.forecast as forecast
import src.viz as viz
import src.reporting as reporting
from src.metrics import *

st.set_page_config(page_title="Energy POC", layout="wide", page_icon="⚡")

# --- CACHED DATA LOADING ---
@st.cache_data
def load_and_process_data(file, sheet_name=None):
    # 1. Read
    raw = io.read_energy_excel(file)
    if raw.empty:
        return raw
    
    # Filter sheet if needed
    if sheet_name and 'sheet' in raw.columns:
        df = raw[raw['sheet'] == sheet_name].copy()
    else:
        df = raw.copy()

    # 2. Transform/Clean
    df = transform.normalize_columns(df)
    df = transform.build_timestamp(df)
    df = transform.clean_numeric(df)
    df = transform.add_time_features(df)
    
    return df

# --- SIDEBAR ---
st.sidebar.title("⚡ Energy POC")
uploaded_file = st.sidebar.file_uploader("Upload Excel File", type=["xlsx"])

# Defaults
k_clusters = 4
z_thresh = DEFAULT_Z_THRESH
horizon = DEFAULT_HORIZON
target_metric = DEFAULT_TARGET_METRIC

if uploaded_file:
    # Pre-read to get sheets?
    # reading whole file to get sheets might be slow if huge.
    # But io.read_energy_excel reads all. 
    # Let's read once.
    
    # We load full Dataframe first to get sheet names for UI?
    # Or just load.
    with st.spinner("Loading Data..."):
        # We need a way to select sheet BEFORE processing everything if we want to save memory?
        # But user wants "Single entry: File upload -> auto analysis". 
        # So lets load everything nicely.
        full_df = load_and_process_data(uploaded_file)
    
    if full_df.empty:
        st.error("Uploaded file is empty or could not be read.")
    else:
        # Sheet Selection
        sheet_options = ["All Sheets"]
        if 'sheet' in full_df.columns:
            unique_sheets = full_df['sheet'].unique().tolist()
            sheet_options.extend(unique_sheets)
        
        selected_sheet = st.sidebar.selectbox("Sheet", sheet_options)
        
        # Filter Data for Analysis
        if selected_sheet != "All Sheets":
             df_analysis = full_df[full_df['sheet'] == selected_sheet].copy()
        else:
             df_analysis = full_df.copy()

        # Check critical columns
        missing_cols = [c for c in ['timestamp', target_metric] if c not in df_analysis.columns]
        if missing_cols:
            st.error(f"Missing critical columns after processing: {missing_cols}. Please check your Excel headers.")
            st.warning(f"Available columns: {df_analysis.columns.tolist()}")
        else:
            # Further Config
            st.sidebar.markdown("---")
            st.sidebar.header("Parameters")
            target_metric = st.sidebar.selectbox("Target Metric", NUMERIC_COLUMNS, index=0)
            k_clusters = st.sidebar.slider("Clusters (k)", 2, 8, DEFAULT_K)
            z_thresh = st.sidebar.slider("Anomaly Threshold (Z)", 2.0, 5.0, DEFAULT_Z_THRESH)
            horizon = st.sidebar.selectbox("Horizon (Hours)", [24, 48, 168], index=0)

            # Recalculate features that depend on target or params
            df_analysis = transform.add_rolling_features(df_analysis, target_metric)

            # --- TABS ---
            tab_dq, tab_pat, tab_anom, tab_fc, tab_exp = st.tabs([
                "📊 Data Quality", "📈 Patterns", "🚨 Anomalies", "🔮 Forecast", "📤 Export"
            ])

            # 1. Data Quality
            with tab_dq:
                st.header("Data Quality Checks")
                dq_stats = quality.dq_checks(df_analysis)
                col1, col2 = st.columns(2)
                col1.json(dq_stats)
                
                missing_df = quality.missing_hours(df_analysis)
                if not missing_df.empty:
                    col2.warning(f"Found {len(missing_df)} missing hours.")
                    col2.dataframe(missing_df.head(50), height=300)
                else:
                    col2.success("No missing hours detected.")

            # 2. Patterns
            with tab_pat:
                st.header("Pattern Analysis")
                
                df_clustered = patterns.cluster_patterns(df_analysis, k=k_clusters)
                
                col_p1, col_p2 = st.columns([2, 1])
                fig_ts = viz.plot_time_series(df_clustered, target_metric, title="History")
                col_p1.pyplot(fig_ts)
                
                fig_prof = viz.plot_cluster_profile(df_clustered, target_metric)
                col_p2.pyplot(fig_prof)

                st.markdown("### Cluster Distribution")
                st.bar_chart(df_clustered['cluster'].value_counts())

            # 3. Anomalies
            with tab_anom:
                st.header("Anomaly Detection")
                df_anom = patterns.detect_anomalies(df_analysis, z_thresh=z_thresh)
                
                anomalies = df_anom[df_anom['is_anomaly']]
                st.info(f"Detected {len(anomalies)} anomalies (Z > {z_thresh})")
                
                fig_anom = viz.plot_anomalies(df_anom, target_metric)
                st.pyplot(fig_anom)
                
                if not anomalies.empty:
                    st.dataframe(anomalies[['timestamp', target_metric, 'z_score', 'roll_24_mean']].sort_values('z_score', key=abs, ascending=False).head(50))

            # 4. Forecast
            with tab_fc:
                st.header(f"Forecast ({horizon} Hours)")
                
                model_choice = st.radio("Model", ["Seasonal Naive", "SARIMAX"], horizontal=True)
                
                if st.button("Run Forecast", type="primary"):
                    with st.spinner("Forecasting..."):
                        last_ts = df_analysis['timestamp'].max()
                        future_index = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon, freq='H')
                        
                        metrics = {}
                        forecast_series = pd.Series()
                        
                        if model_choice == "Seasonal Naive":
                            preds = forecast.seasonal_naive(df_analysis, target_metric, horizon=horizon)
                            forecast_series = pd.Series(preds.values, index=future_index)
                            
                            # Simple backtest on last horizon
                            if len(df_analysis) > horizon + 168:
                                actual_last = df_analysis.iloc[-horizon:][target_metric].values
                                pred_last = df_analysis.iloc[-horizon-168:-168][target_metric].values
                                metrics = forecast.calculate_metrics(actual_last, pred_last)

                        else: # SARIMAX
                            try:
                                train, _, preds = forecast.sarimax_forecast(df_analysis, target_metric, horizon=horizon)
                                # Alignment
                                if isinstance(preds, pd.Series):
                                     # Force index
                                     preds.index = future_index
                                forecast_series = preds
                                metrics = {"Info": "Future forecast only (SARIMAX)"}
                            except Exception as e:
                                st.error(f"SARIMAX failed: {e}. Falling back to Seasonal Naive.")
                                preds = forecast.seasonal_naive(df_analysis, target_metric, horizon=horizon)
                                forecast_series = pd.Series(preds.values, index=future_index)
                        
                        # Display
                        st.session_state['fc_series'] = forecast_series
                        st.session_state['fc_metrics'] = metrics
                        st.session_state['fc_model'] = model_choice
                        
                # Show results if available
                if 'fc_series' in st.session_state:
                    col_f1, col_f2 = st.columns([3, 1])
                    
                    hist_series = df_analysis.set_index('timestamp')[target_metric]
                    fig_fc = viz.plot_forecast(hist_series, st.session_state['fc_series'], title=f"{st.session_state['fc_model']} Forecast")
                    st.session_state['fc_fig'] = fig_fc # stash for report
                    
                    col_f1.pyplot(fig_fc)
                    col_f2.subheader("Error Metrics")
                    col_f2.json(st.session_state['fc_metrics'])
                    col_f2.dataframe(st.session_state['fc_series'].to_frame("Forecast").head(10))

            # 5. Export Report
            with tab_exp:
                st.header("Export Report")
                st.write("Generates a folder containing HTML report, CSV data, and PNG plots.")
                
                if st.button("Generate & Save Report", type="primary"):
                    with st.spinner("Generating artifacts..."):
                        # Gather all pieces
                        # Re-run lightweight logic to ensure fresh objects
                        
                        # 1. Figures
                        # Need to recreate figs to save them safely 
                        f_ts = viz.plot_time_series(df_analysis, target_metric)
                        f_prof = viz.plot_cluster_profile(patterns.cluster_patterns(df_analysis, k=k_clusters), target_metric)
                        f_anom = viz.plot_anomalies(patterns.detect_anomalies(df_analysis, z_thresh), target_metric)
                        f_fc = st.session_state.get('fc_fig', None)
                        
                        figs = {
                            "timeseries.png": f_ts,
                            "cluster_profile.png": f_prof,
                            "anomalies.png": f_anom,
                            "forecast.png": f_fc
                        }
                        
                        # 2. Data
                        valid_df = patterns.detect_anomalies(df_analysis, z_thresh)
                        anomalies_top = valid_df[valid_df['is_anomaly']].sort_values('z_score', key=abs, ascending=False).head(50)
                        
                        final_fc = st.session_state.get('fc_series', pd.Series())
                        if not final_fc.empty:
                            fc_df = final_fc.to_frame("Forecast")
                        else:
                            fc_df = pd.DataFrame()
                            
                        # 3. Meta
                        meta = {
                            "model": st.session_state.get('fc_model', "None"),
                            "target": target_metric,
                            "horizon": horizon
                        }
                        
                        report_path = reporting.generate_report(
                            dq_metrics=quality.dq_checks(df_analysis),
                            missing_hours_df=quality.missing_hours(df_analysis),
                            anomalies_df=anomalies_top,
                            forecast_df=fc_df,
                            forecast_metrics=st.session_state.get('fc_metrics', {}),
                            figs=figs,
                            report_meta=meta
                        )
                        
                        st.success(f"Report saved to: {report_path}")
                        st.code(f"Folder: {report_path}", language="text")

else:
    st.info("👋 Welcome! Please upload an Excel file to begin analysis.")
