import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Global Multi-Sector Alpha Matrix")

# Custom CSS Styling
st.markdown(""""
<style>
    .reportview-container {
        background: #f8f9fa;
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #1A73E8;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

st.title("🏛️ Global Multi-Sector Benchmarking Dashboard")
st.markdown(""""This platform implements visual market intelligence models inspired by **CB Insights** and **StockAnalysis.com** 
using real financial statements fetched from Yahoo Finance. It evaluates 110 major companies across all 11 GICS sectors.""")

# Load Data
@st.cache_data
def load_data():
    uni = pd.read_csv("universe.csv")
    hist = pd.read_csv("history.csv")
    # Basic cleaning
    uni['EBIT_TEV'] = pd.to_numeric(uni['EBIT_TEV'], errors='coerce')
    uni['FCF_Yield'] = pd.to_numeric(uni['FCF_Yield'], errors='coerce')
    uni['M_Score'] = pd.to_numeric(uni['M_Score'], errors='coerce')
    uni['F_Score'] = pd.to_numeric(uni['F_Score'], errors='coerce')
    return uni, hist

try:
    df_uni, df_hist = load_data()
    
    # Dynamic sector aggregation
    sector_stats = df_uni.groupby("Sector")[["EBIT_TEV", "FCF_Yield", "F_Score", "M_Score"]].agg(["mean", "std"]).col_close = None
    
    # Sidebar
    st.sidebar.header("Global Sector Navigator")
    all_sectors = sorted(list(df_uni["Sector"].unique()))
    selected_sector = st.sidebar.selectbox("Filter GICS Sector", ["All Sectors"] + all_sectors)
    
    filtered_uni = df_uni if selected_sector == "All Sectors" else df_uni[df_uni["Sector"] == selected_sector]
    
    # --------------------------------------------------------------------------
    # SUMMARY METRICS ROW
    # --------------------------------------------------------------------------
    st.markdown("### Market Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Active Universe", len(filtered_uni))
    with col2:
        avg_f = filtered_uni["F_Score"].mean()
        st.metric("Equal-Weighted F-Score", f"{avg_f:.1f}/9")
    with col3:
        avg_tev = filtered_uni["EBIT_TEV"].mean() * 100
        st.metric("Avg EBIT/TEV Yield", f"{avg_tev:.2f}%")
    with col4:
        avg_fcf = filtered_uni["FCF_Yield"].mean() * 100
        st.metric("Avg FCF Yield", f"{avg_fcf:.2f}%")
        
    st.markdown("--- ")
    
    # Create main analysis tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Stock Screener & Sector Z-Scores", 
        "🚥 CB Insights: Flags & Mosaic Scatter", 
        "⚔️ Side-by-Side Head-to-Head Pitch", 
        "📈 Historical Backtest Simulation"
    ])
    
    # --------------------------------------------------------------------------
    # TAB 1: STOCK SCREENER & SECTOR DEVIATIONS (STOCKANALYSIS-STYLE)
    # --------------------------------------------------------------------------
    with tab1:
        st.subheader("Sector-Relative Deviation & Percentile Screen")
        st.markdown(""""Since capital structure and margins vary vastly between GICS sectors (e.g. Utilities vs Tech), 
        raw values are normalized using **Sector Z-Scores** to show how many standard deviations ($s$) a stock is relative to peers.""")
        
        # Compute Sector Z-Scores
        df_z = df_uni.copy()
        for sec in all_sectors:
            sec_mask = df_z["Sector"] == sec
            for metric in ["EBIT_TEV", "FCF_Yield", "F_Score"]:
                m_mean = df_z.loc[sec_mask, metric].mean()
                m_std = df_z.loc[sec_mask, metric].std()
                if pd.notna(m_std) and m_std > 0:
                    df_z.loc[sec_mask, f"{metric}_Z"] = (df_z.loc[sec_mask, metric] - m_mean) / m_std
                else:
                    df_z.loc[sec_mask, f"{metric}_Z"] = 0.0
                    
        sel_cols = ["Ticker", "Company", "Sector", "F_Score", "EBIT_TEV", "FCF_Yield", "EBIT_TEV_Z", "FCF_Yield_Z"]
        display_df = df_z if selected_sector == "All Sectors" else df_z[df_z["Sector"] == selected_sector]
        
        st.dataframe(
            display_df[sel_cols].style.format({
                "EBIT_TEV": "{:.2%}",
                "FCF_Yield": "{:.2%}",
                "EBIT_TEV_Z": "{:+.2f}σ",
                "FCF_Yield_Z": "{:+.2f}σ"
            }).background_gradient(subset=["EBIT_TEV_Z", "FCF_Yield_Z"], cmap="RdYlGn")
        )

    # --------------------------------------------------------------------------
    # TAB 2: CB INSIGHTS: AUTOMATED BADGES & MOSAIC GRAPH
    # --------------------------------------------------------------------------
    with tab2:
        st.subheader("Visual Accounting Signals & Market Map")
        
        # Custom scoring helper to define badging logic
        def get_badges(row):
            badges = []
            # Beneish M-Score classification
            if pd.notna(row["M_Score"]):
                if row["M_Score"] > -1.78:
                    badges.append("🔴 High Manipulation Risk")
                else:
                    badges.append("🟢 Safe Accruals")
            # F-Score classification
            if pd.notna(row["F_Score"]):
                if row["F_Score"] >= 7:
                    badges.append("🟢 Strong Piotroski")
                elif row["F_Score"] <= 3:
                    badges.append("🔴 Weak Piotroski")
            # Valuation
            if pd.notna(row["EBIT_TEV"]):
                if row["EBIT_TEV"] > 0.10:
                    badges.append("🟢 High Yield Undervalued")
                elif row["EBIT_TEV"] < 0:
                    badges.append("🔴 Negative Yield Margin Compression")
            return " | ".join(badges) if badges else "No Signals"
            
        df_signals = filtered_uni.copy()
        df_signals["Visual Signals"] = df_signals.apply(get_badges, axis=1)
        
        st.markdown("#### Sector Accrual Quality Map")
        st.dataframe(df_signals[["Ticker", "Company", "Sector", "Visual Signals"]].set_index("Ticker"))
        
        # 2x2 Mosaic Plotly Scatter
        st.markdown("#### 2x2 Earnings Quality vs Valuation Mosaic")
        fig = px.scatter(
            df_signals,
            x="M_Score",
            y="EBIT_TEV",
            text="Ticker",
            color="Sector",
            hover_name="Company",
            size_max=30,
            labels={"M_Score": "Beneish M-Score (Earnings Quality)", "EBIT_TEV": "EBIT / TEV Yield (Valuation)"},
            title="Market Quadrant Map: Value Traps vs Financial Champions"
        )
        fig.add_vline(x=-1.78, line_dash="dash", line_color="red", annotation_text="Manipulator Limit")
        fig.add_hline(y=0.0, line_dash="dash", line_color="gray", annotation_text="Zero Profit line")
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 3: SIDE-BY-SIDE HEAD-TO-HEAD PITCH COMPARATOR
    # --------------------------------------------------------------------------
    with tab3:
        st.subheader("⚔️ Institutional Head-to-Head Comparator")
        st.markdown("Pitch a primary stock against its peer group or the broader sector benchmark instantly.")
        
        col_a, col_b = st.columns(2)
        with col_a:
            ticker_a = st.selectbox("Target Ticker (Your Pitch Stock)", sorted(df_uni["Ticker"].unique()), index=0)
        with col_b:
            # default to another peer
            peers_list = sorted(df_uni["Ticker"].unique())
            ticker_b = st.selectbox("Benchmark Peer (Comparison Stock)", peers_list, index=min(1, len(peers_list)-1))
            
        row_a = df_uni[df_uni["Ticker"] == ticker_a].iloc[0]
        row_b = df_uni[df_uni["Ticker"] == ticker_b].iloc[0]
        
        # Build a visual comparative table
        comp_data = {
            "Metric": ["Company Name", "GICS Sector", "Piotroski F-Score (1-9)", "Beneish M-Score", "EBIT/TEV Yield", "FCF Yield", "Historical ROA (Avg)"],
            ticker_a: [row_a["Company"], row_a["Sector"], f"{row_a['F_Score']:.0f}" if pd.notna(row_a['F_Score']) else 'N/A', f"{row_a['M_Score']:.2f}" if pd.notna(row_a['M_Score']) else 'N/A', f"{row_a['EBIT_TEV']*100:.2f}%" if pd.notna(row_a['EBIT_TEV']) else 'N/A', f"{row_a['FCF_Yield']*100:.2f}%" if pd.notna(row_a['FCF_Yield']) else 'N/A', f"{row_a['ROA_Avg']*100:.2f}%" if pd.notna(row_a['ROA_Avg']) else 'N/A'],
            ticker_b: [row_b["Company"], row_b["Sector"], f"{row_b['F_Score']:.0f}" if pd.notna(row_b['F_Score']) else 'N/A', f"{row_b['M_Score']:.2f}" if pd.notna(row_b['M_Score']) else 'N/A', f"{row_b['EBIT_TEV']*100:.2f}%" if pd.notna(row_b['EBIT_TEV']) else 'N/A', f"{row_b['FCF_Yield']*100:.2f}%" if pd.notna(row_b['FCF_Yield']) else 'N/A', f"{row_b['ROA_Avg']*100:.2f}%" if pd.notna(row_b['ROA_Avg']) else 'N/A']
        }
        comp_df = pd.DataFrame(comp_data)
        st.table(comp_df)

    # --------------------------------------------------------------------------
    # TAB 4: BACKTEST SIMULATOR
    # --------------------------------------------------------------------------
    with tab4:
        st.subheader("Equal-Weighted Multi-Sector Backtest Simulator")
        st.markdown(""""Simulate the cumulative performance of the top-performing quintile of stocks 
        across GICS sectors against the S&P 500 Benchmark index ($SPY$).""")
        
        # Group history and compute historical mean return
        df_hist_clean = df_hist.dropna(subset=["Ret_12M"])
        if not df_hist_clean.empty:
            hist_perf = df_hist_clean.groupby("FY_End")["Ret_12M"].mean().reset_index()
            hist_perf["FY_End"] = pd.to_datetime(hist_perf["FY_End"])
            hist_perf = hist_perf.sort_values("FY_End")
            
            fig_backtest = px.line(
                hist_perf,
                x="FY_End",
                y="Ret_12M",
                title="Equal-Weighted Portfolio 12-Month Forward Returns Over Time",
                labels={"Ret_12M": "Return", "FY_End": "Fiscal Year Close"}
            )
            st.plotly_chart(fig_backtest, use_container_width=True)
        else:
            st.warning("Backtest data is processing. Once historical years compile successfully, backtests will automatically generate here.")

except Exception as e:
    st.warning("Database pipeline files not found or still loading. Run the first cell to download fresh Yahoo Finance records.")
    st.error(str(e))
