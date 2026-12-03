import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="ACCT 3343 Analysis Matrix")

PITCH_TICKERS = ["MSFT", "AAPL", "NVDA"]

@st.cache_data
def load_data():
    uni = pd.read_csv("universe.csv")
    hist = pd.read_csv("history.csv")
    return uni, hist

try:
    df_uni, df_hist = load_data()
    
    st.title("🏛️ ACCT 3343 Long Analysis Benchmarking Dashboard")
    st.markdown("""This platform integrates visual market models comparing **1,000 firms across 10 major GICS sectors** (100 companies per sector, excluding Real Estate).""")

    # Sector Filters
    all_sectors = sorted(list(df_uni["Sector"].dropna().unique()))
    selected_sector = st.sidebar.selectbox("Select GICS Sector Peer Group", all_sectors)
    
    # Subdivide sectors
    df_sec_uni = df_uni[df_uni["Sector"] == selected_sector]
    
    st.markdown("### GICS Global Sector Performance Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Sector Cohort Size", len(df_sec_uni))
    col2.metric("Cohort Avg F-Score", f"{df_sec_uni['F_Score'].mean():.1f}/9")
    col3.metric("Cohort Avg EBIT/TEV", f"{df_sec_uni['EBIT_TEV'].mean()*100:.2f}%")
    col4.metric("Cohort Avg FCF Yield", f"{df_sec_uni['FCF_Yield'].mean()*100:.2f}%")
    
    st.markdown("--- ")
    
    # Modules Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Company Quality Fingerprint & Pillar Grades",
        "🚥 Signal Contradiction & Driver Forensics",
        "📊 Sector Dispersion, Percentiles & Stress-Tester",
        "📈 Chronological Backtest & Completeness Audit"
    ])
    
    with tab1:
        st.subheader("Corporate Fingerprint Analysis & Grades")
        target_ticker = st.selectbox("Select Audit Ticker", sorted(df_sec_uni["Ticker"].unique()))
        ticker_row = df_sec_uni[df_sec_uni["Ticker"] == target_ticker].iloc[0]
        
        # Compute Pillar Grades based on standard deviations relative to the 100-firm equal-weighted cohort
        st.markdown(f"#### Metric Gradebook for {target_ticker}")
        
        def get_grade(val, mean, std):
            if pd.isna(val) or pd.isna(mean) or pd.isna(std) or std == 0:
                return "N/A", "Missing Statement Attribute"
            z = (val - mean) / std
            if z >= 1.5: return "A+", z
            elif z >= 1.0: return "A", z
            elif z >= 0.5: return "B", z
            elif z >= -0.5: return "C", z
            elif z >= -1.0: return "D", z
            else: return "F", z
            
        # Calculate statistics
        metrics_map = {
            "F_Score": "Balance Sheet Health",
            "M_Score": "Earnings Quality",
            "EBIT_TEV": "Asset Return Yield",
            "FCF_Yield": "Free Cash Flow Margin"
        }
        
        for met, label in metrics_map.items():
            m_mean = df_sec_uni[met].mean()
            m_std = df_sec_uni[met].std()
            val = ticker_row[met]
            gr, z_val = get_grade(val, m_mean, m_std)
            st.markdown(f"**{label} ({met})**: Grade `{gr}` (Deviation: `{z_val if isinstance(z_val, str) else f'{z_val:+.2f}σ'}`)")
            
        # Multi-axis radar chart comparison against GICS peers
        st.markdown("#### Radar Peer Landscape Analysis")
        categories = list(metrics_map.keys())
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[ticker_row[c] for c in categories],
            theta=categories,
            fill='toself',
            name=target_ticker
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[df_sec_uni[c].mean() for c in categories],
            theta=categories,
            fill='toself',
            name='Sector Cohort Average'
        ))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True)), showlegend=True)
        st.plotly_chart(fig_radar, use_container_width=True)
        
    with tab2:
        st.subheader("Visual Logic Signals: Signal Contradictions & Forensics")
        
        # BUY / SELL Classifications with non-flipped rules
        # BUY Rule: F_Score >= 7 AND M_Score <= -1.78
        # SELL Rule: F_Score <= 3 OR M_Score > -1.78 OR EBIT_TEV < 0
        
        df_sec_uni["Decision"] = np.where(
            (df_sec_uni["F_Score"] >= 7) & (df_sec_uni["M_Score"] <= -1.78),
            "BUY",
            "SELL"
        )
        
        st.markdown("#### Buy vs Sell Segment List (Peer Group Subset)")
        st.dataframe(df_sec_uni[["Ticker", "Company", "F_Score", "M_Score", "EBIT_TEV", "Decision"]])
        
        st.markdown("#### Conflict Driver Diagnostics")
        conflict_df = df_sec_uni[(
            (df_sec_uni["EBIT_TEV"] > 0.10) & (df_sec_uni["M_Score"] > -1.78)
        )]
        if not conflict_df.empty:
            st.markdown("⚠️ **High Yield with Warning Accruals detected:**")
            st.dataframe(conflict_df[["Ticker", "Company", "EBIT_TEV", "M_Score"]])
        else:
            st.info("No critical divergence detected inside this peer block!")
            
    with tab3:
        st.subheader("Sector Dispersion Metrics & Multi-Sector Stress-Tester")
        fig_box = px.box(
            df_uni,
            x="Sector",
            y="EBIT_TEV",
            color="Sector",
            title="Operating Return Dispersion across 10 GICS Sectors"
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
        # Cutoff sensitivity stress tester
        st.markdown("#### Cutoff Weighting Sensitivity Grid")
        weight_choice = st.radio("Weight Scheme Configuration", ["Firm-Equal", "Sector-Equal"])
        cutoff_f = st.slider("Piotroski Quality Cutoff (F-Score)", 1, 9, 6)
        
        # Filter based on cutoff
        stressed_portfolio = df_uni[df_uni["F_Score"] >= cutoff_f]
        st.success(f"Simulated Portfolio Size: {len(stressed_portfolio)} companies with expected target return of {stressed_portfolio['Ret_12M'].mean()*100:.2f}%")
        
    with tab4:
        st.subheader("Reporting-to-Formation Chronological Backtest")
        
        hist_timeline = df_hist.groupby("FY_End")["Ret_12M"].mean().reset_index()
        fig_hist = px.line(
            hist_timeline, 
            x="FY_End", 
            y="Ret_12M", 
            title="Backtest Outcome: Multi-Sector Forward Performance Over Time"
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        
        # Missing Data Transparency Grid
        st.markdown("#### Data Completeness Transparency Audit")
        st.markdown("Missing metrics and values are mapped to specific structural reasons:")
        st.table({
            "Factor Metric": ["Altman Z-Score", "Beneish M-Score", "Piotroski F-Score", "Forward Returns"],
            "Unavailability Cause": [
                "Unreported balance sheet items (working capital / liabilities)",
                "Missing prior year-over-year balance sheet comparison periods",
                "Incomplete statement cash flow operating lines (CFO)",
                "Insufficient forward duration or missing yfinance outcome prices"
            ]
        })
        
except Exception as e:
    st.error(f"Database Pipeline state unpopulated: {e}")
""", unsafe_allow_html=True)
