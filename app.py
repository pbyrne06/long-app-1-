import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(layout="wide", page_title="Global Sector Alpha Matrix")

PITCH_TICKERS = ["MSFT", "AMZN"]

# Custom styling blocks
st.markdown("""
<style>
    .reportview-container { background: #f8f9fa; }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 8px;
        border-left: 5px solid #1A73E8;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 15px;
    }
    .badge {
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 12px;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_workspace_data():
    uni = pd.read_csv("universe.csv")
    hist = pd.read_csv("history.csv")
    return uni, hist

try:
    df_uni, df_hist = load_workspace_data()
    
    st.title("🏛️ Global Multi-Sector Alpha Matrix")
    st.markdown("""This platform implements visual market intelligence models inspired by **CB Insights** and **StockAnalysis.com**
using real financial statements fetched from Yahoo Finance. It evaluates major companies across all 11 GICS sectors.""")

    # Sector Filters
    st.sidebar.header("Sector Alpha Navigation")
    all_sectors = sorted(list(df_uni["Sector"].dropna().unique()))
    selected_sector = st.sidebar.selectbox("Filter GICS Sector", ["All Sectors"] + all_sectors)
    filtered_uni = df_uni if selected_sector == "All Sectors" else df_uni[df_uni["Sector"] == selected_sector]

    # Key Performance Metrics row
    st.markdown("### Market Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Active Universe Size", len(filtered_uni))
    with col2:
        f_score_mean = filtered_uni["F_Score"].mean()
        st.metric("Average F-Score", f"{f_score_mean:.2f}/9" if pd.notna(f_score_mean) else "N/A")
    with col3:
        tev_mean = filtered_uni["EBIT_TEV"].mean() * 100
        st.metric("Avg EBIT/TEV Yield", f"{tev_mean:.2f}%" if pd.notna(tev_mean) else "N/A")
    with col4:
        fcf_mean = filtered_uni["FCF_Yield"].mean() * 100
        st.metric("Avg FCF Yield", f"{fcf_mean:.2f}%" if pd.notna(fcf_mean) else "N/A")

    st.markdown("--- ")

    tab1, tab2, tab3 = st.tabs([
        "🎯 Stock Screener & Deviation Analysis",
        "🚥 CB Insights: Accrual Landscapes",
        "🔍 StockAnalysis: Detail Drilldowns"
    ])

    with tab1:
        st.subheader("Multi-Sector Screener Table")
        view_toggle = st.radio(
            "View Configuration Option",
            ["Raw Formula Inputs", "Qualitative Scores", "Sector Average Deviations (±σ)"],
            horizontal=True
        )

        # Process raw view columns
        if view_toggle == "Raw Formula Inputs":
            display_cols = ["Ticker", "Company", "Sector", "EBIT_TEV", "FCF_Yield", "ROA_Avg", "FCFA_Avg"]
            temp_df = filtered_uni[display_cols].copy()
            st.dataframe(
                temp_df.style.format({
                    "EBIT_TEV": "{:.2%}",
                    "FCF_Yield": "{:.2%}",
                    "ROA_Avg": "{:.2%}",
                    "FCFA_Avg": "{:.2%}"
                })
            )
        elif view_toggle == "Qualitative Scores":
            display_cols = ["Ticker", "Company", "Sector", "F_Score", "M_Score", "GM_Std"]
            temp_df = filtered_uni[display_cols].copy()
            st.dataframe(
                temp_df.style.format({
                    "F_Score": "{:.1f}",
                    "M_Score": "{:.2f}",
                    "GM_Std": "{:.2%}"
                })
            )
        else:
            # Calculate Deviation scores dynamically
            dev_cols = ["EBIT_TEV", "FCF_Yield", "F_Score"]
            dev_df = filtered_uni[["Ticker", "Company", "Sector"] + dev_cols].copy()
            for col in dev_cols:
                sec_mean = filtered_uni.groupby("Sector")[col].transform("mean")
                sec_std = filtered_uni.groupby("Sector")[col].transform("std")
                dev_df[f"{col}_SecDev"] = (dev_df[col] - sec_mean) / sec_std.replace(0, np.nan)
            
            st.dataframe(
                dev_df.style.format({
                    "EBIT_TEV_SecDev": "{:+,.2f}σ",
                    "FCF_Yield_SecDev": "{:+,.2f}σ",
                    "F_Score_SecDev": "{:+,.2f}σ"
                }).background_gradient(cmap="RdYlGn", subset=[f"{c}_SecDev" for c in dev_cols])
            )

    with tab2:
        st.subheader("Accrual Landscapes & CB Insights Visual Flags")
        
        # Qualitative checks
        def generate_qual_signals(row):
            signals = []
            if pd.notna(row.get("F_Score")) and row["F_Score"] >= 7:
                signals.append("🟢 Cash-Backed Earnings")
            if pd.notna(row.get("M_Score")) and row["M_Score"] > -1.78:
                signals.append("🔴 Accrual Divergence (Red Alert)")
            elif pd.notna(row.get("M_Score")):
                signals.append("🟢 Safe Accruals")
            if pd.notna(row.get("EBIT_TEV")) and row["EBIT_TEV"] < 0:
                signals.append("⚠️ Margin Quality Watch")
            
            # Completeness check
            required_keys = ["F_Score", "M_Score", "EBIT_TEV", "FCF_Yield"]
            missing = [k for k in required_keys if pd.isna(row.get(k))]
            if missing:
                signals.append("⚪ Incomplete Inputs")
            return " | ".join(signals) if signals else "No Flags Active"

        landscape_df = filtered_uni.copy()
        landscape_df["Quality Badges"] = landscape_df.apply(generate_qual_signals, axis=1)
        
        st.dataframe(landscape_df[["Ticker", "Company", "Sector", "Quality Badges"]].set_index("Ticker"))

        # 2x2 Plotly Sector Scatter Chart
        fig = px.scatter(
            landscape_df,
            x="M_Score",
            y="EBIT_TEV",
            text="Ticker",
            color="Sector",
            size="Market_Cap" if "Market_Cap" in landscape_df.columns else None,
            title="Sector Landscape Matrix: Accrual Risks vs Asset Yields",
            labels={"M_Score": "Beneish Accrual Score (Manipulation Threshold: -1.78)", "EBIT_TEV": "Operating Yield (EBIT / TEV)"}
        )
        fig.add_vline(x=-1.78, line_dash="dot", line_color="red", annotation_text="High Manipulation Accrual Risk")
        fig.add_hline(y=0.0, line_dash="dot", line_color="gray", annotation_text="Zero-Yield Threshold")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Company Drilldown Card & Data-Completeness Grid")
        target_ticker = st.selectbox("Select Company for Detailed Audit", sorted(filtered_uni["Ticker"].unique()))
        ticker_row = filtered_uni[filtered_uni["Ticker"] == target_ticker].iloc[0]

        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown(f"### Performance Drivers: {target_ticker}")
            drivers = []
            if pd.notna(ticker_row.get("F_Score")):
                drivers.append(("Piotroski Balance Sheet Health", ticker_row["F_Score"], "High values indicate asset expansion and solid liquidity."))
            if pd.notna(ticker_row.get("M_Score")):
                drivers.append(("Accrual Quality Index", ticker_row["M_Score"], "Under -1.78 suggests solid cash conversion metrics."))
            if pd.notna(ticker_row.get("EBIT_TEV")):
                drivers.append(("Operating Yield (EBIT/TEV)", ticker_row["EBIT_TEV"], "Measures relative yield output to capital deployed."))
            if pd.notna(ticker_row.get("FCF_Yield")):
                drivers.append(("Free Cash Flow Yield", ticker_row["FCF_Yield"], "Indicates yield returning power to equity holders."))
            
            for title, val, desc in drivers:
                st.markdown(f"**{title}**: `{val:.3f}`")
                st.caption(desc)

        with col_right:
            st.markdown("### Financial Statement Completeness Audit")
            audit_keys = ["F_Score", "M_Score", "EBIT_TEV", "FCF_Yield", "ROA_Avg", "FCFA_Avg", "GM_Std"]
            completeness = []
            for k in audit_keys:
                status = "🟢 Populated" if pd.notna(ticker_row.get(k)) else "🔴 Blank (Missing/Unreported)"
                completeness.append({"Fundamental Item": k, "Status": status})
            
            st.table(pd.DataFrame(completeness))

except Exception as e:
    st.warning("⚠️ Financial Database offline. Run the pipeline script to construct the files locally.")
    st.exception(e)
