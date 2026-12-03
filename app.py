import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Global Sector Alpha Matrix")

# Custom CSS Styling
st.markdown("""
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
    .explanation-box {
        background-color: #f1f3f4;
        padding: 12px;
        border-radius: 6px;
        border-left: 4px solid #15c8a0;
        margin-bottom: 15px;
        font-size: 14px;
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

    st.title("🏛️ Global Multi-Sector Alpha Matrix Dashboard")
    st.markdown("""This platform implements visual market intelligence models inspired by **CB Insights** and **StockAnalysis.com**
    to evaluate 1,000 major companies across 10 GICS sectors (100 companies per sector). It allows investors to perform 
    earnings quality forensic screens and benchmark corporate performance using objective quantitative metrics.""")

    # Sector Filters
    st.sidebar.header("Global Sector Navigator")
    all_sectors = sorted(list(df_uni["Sector"].dropna().unique()))
    selected_sector = st.sidebar.selectbox("Filter GICS Sector Group", ["All Sectors"] + all_sectors)
    filtered_uni = df_uni if selected_sector == "All Sectors" else df_uni[df_uni["Sector"] == selected_sector]

    # Market Overview row
    st.markdown("### Market Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Active Universe Size", len(filtered_uni))
    with col2:
        avg_f = filtered_uni["F_Score"].mean()
        st.metric("Weighted Piotroski F-Score", f"{avg_f:.1f}/9" if pd.notna(avg_f) else "N/A")
    with col3:
        avg_tev = filtered_uni["EBIT_TEV"].mean() * 100
        st.metric("Avg EBIT/TEV Operating Yield", f"{avg_tev:.2f}%" if pd.notna(avg_tev) else "N/A")
    with col4:
        avg_fcf = filtered_uni["FCF_Yield"].mean() * 100
        st.metric("Avg Free Cash Flow Yield", f"{avg_fcf:.2f}%" if pd.notna(avg_fcf) else "N/A")

    st.markdown("--- ")

    # Multi-tab analysis dashboard with requested tab order
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚥 Buy vs Sell Segment List & Forensic Signals",
        "🎯 Company Quality Fingerprint & Pillar Grades",
        "⚔️ Side-by-Side Stock Comparator",
        "📊 Sector Valuation Dispersion & Stress-Tester",
        "📈 Chronological Backtest & Completeness Audit"
    ])

    with tab1:
        st.subheader("Forensic Signal Analysis & Segment Classifications")
        
        st.markdown("""
        <div class="explanation-box">
            <strong>How to read this screen:</strong> Here we combine the <strong>Piotroski F-Score</strong> (measuring overall balance sheet strength) 
            and the <strong>Beneish M-Score</strong> (measuring statistical earnings manipulation risk) to automatically partition the market.
            <br>• <strong>BUY signals:</strong> Highlight companies with strong fundamental health (F-Score ≥ 7) and clean, conservative accounting accruals (M-Score ≤ -1.78).
            <br>• <strong>SELL/HOLD signals:</strong> Flag companies with deteriorating trends or warning flags that suggest accrual-based profit inflation.
        </div>
        """, unsafe_allow_html=True)

        # Generate Decisions
        df_signals = filtered_uni.copy()
        df_signals["Decision"] = np.where(
            (df_signals["F_Score"] >= 7) & (df_signals["M_Score"] <= -1.78),
            "🟢 BUY (Strong & Safe)",
            "🔴 SELL/HOLD (Review Accruals)"
        )

        # Clean human-readable rename map
        rename_map = {
            "Ticker": "Ticker",
            "Company": "Company Name",
            "Sector": "GICS Sector",
            "F_Score": "Piotroski F-Score",
            "M_Score": "Beneish M-Score",
            "EBIT_TEV": "EBIT / TEV Operating Yield",
            "FCF_Yield": "Free Cash Flow Yield",
            "Decision": "Investment Decision"
        }

        st.markdown("#### Buy vs Sell Classified Peer Group")
        st.dataframe(
            df_signals[list(rename_map.keys())].rename(columns=rename_map).style.format({
                "EBIT / TEV Operating Yield": "{:.2%}",
                "Free Cash Flow Yield": "{:.2%}",
                "Beneish M-Score": "{:.2f}",
                "Piotroski F-Score": "{:.1f}"
            })
        )

        st.markdown("#### Divergent Accrual & Valuation Conflicts")
        st.markdown("""
        <p style='font-size:14px; color:#555;'>
        <strong>Industry Threshold Warning Deviation Notice:</strong> Note that capital-intensive sectors like <strong>Utilities</strong> and 
        <strong>Energy</strong> naturally operate with lower raw cash yields and higher balance sheet leverage relative to asset-light groups such as 
        <strong>Technology</strong> or <strong>Communication Services</strong>. Standard warning triggers must be interpreted with respective sector peer contexts.
        </p>
        """, unsafe_allow_html=True)
        
        # Accrual / Yield conflict filters
        conflicts = df_signals[(df_signals["EBIT_TEV"] > 0.10) & (df_signals["M_Score"] > -1.78)]
        if not conflicts.empty:
            st.warning("⚠️ Warning: High-yielding companies exhibiting abnormal accrual profiles (potential manipulation indicators):")
            st.dataframe(conflicts[["Ticker", "Company", "Sector", "EBIT_TEV", "M_Score"]].rename(columns={
                "EBIT_TEV": "EBIT / TEV Operating Yield",
                "M_Score": "Beneish M-Score"
            }).style.format({"EBIT / TEV Operating Yield": "{:.2%}", "Beneish M-Score": "{:.2f}"}))
        else: 
            st.info("No critical accounting-yield divergences found in this filtered group.")

    with tab2:
        st.subheader("Corporate Fingerprint Analysis & Grades")
        
        st.markdown("""
        <div class="explanation-box">
            <strong>Understanding Pillar Grades:</strong> Corporate quantitative attributes are graded from <strong>A+ to F</strong> 
            by looking at how many standard deviations (σ) a firm deviates from its specific GICS Sector peer average. 
            An <strong>A+</strong> implies elite performance placing it in the top tail, whereas an <strong>F</strong> 
            points to metric weakness far below typical group averages.
        </div>
        """, unsafe_allow_html=True)

        target_ticker = st.selectbox("Select a Company for Detailed Forensic Fingerprint", sorted(filtered_uni["Ticker"].unique()))
        ticker_row = filtered_uni[filtered_uni["Ticker"] == target_ticker].iloc[0]
        ticker_sector = ticker_row["Sector"]
        
        sector_cohort = df_uni[df_uni["Sector"] == ticker_sector]

        def compute_letter_grade(val, mean, std):
            if pd.isna(val) or pd.isna(mean) or pd.isna(std) or std == 0:
                return "N/A (Incomplete Data)", 0.0
            z = (val - mean) / std
            if z >= 1.5: return "A+", z
            elif z >= 1.0: return "A", z
            elif z >= 0.5: return "B", z
            elif z >= -0.5: return "C", z
            elif z >= -1.0: return "D", z
            else: return "F", z

        metrics_to_grade = {
            "F_Score": "Piotroski Balance Sheet Health",
            "M_Score": "Beneish Earnings Quality",
            "EBIT_TEV": "EBIT/TEV Operating Yield",
            "FCF_Yield": "FCF Return Margin"
        }

        st.markdown(f"### Pillar Grade Card: {target_ticker} (Sector: {ticker_sector})")
        
        for col, label in metrics_to_grade.items():
            val = ticker_row[col]
            mean_val = sector_cohort[col].mean()
            std_val = sector_cohort[col].std()
            
            # Flip logic for Beneish M-Score (lower is better, meaning higher quality)
            if col == "M_Score":
                gr, z = compute_letter_grade(-val, -mean_val, std_val)
            else:
                gr, z = compute_letter_grade(val, mean_val, std_val)
                
            st.markdown(f"**{label}**: Grade `{gr}` | Value: `{val:.2f}` (Sector Avg: `{mean_val:.2f}`, Deviation: `{z:+.2f}σ`)")

        # Sector comparison radar map
        st.markdown("#### Sector-Relative Performance Radar Map")
        categories = list(metrics_to_grade.keys())
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[ticker_row[c] for c in categories],
            theta=[metrics_to_grade[c] for c in categories],
            fill='toself',
            name=target_ticker
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[sector_cohort[c].mean() for c in categories],
            theta=[metrics_to_grade[c] for c in categories],
            fill='toself',
            name='Sector Cohort Average'
        ))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True)), showlegend=True)
        st.plotly_chart(fig_radar, use_container_width=True)

    with tab3:
        st.subheader("⚔️ Side-by-Side Head-to-Head Stock Comparator")
        st.markdown("""
        <div class="explanation-box">
            <strong>Compare two assets:</strong> Pick any two companies from the global matrix database to benchmark their fundamental scores, 
            operating returns, cash generation power, and relative sector standings side-by-side.
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            ticker_a = st.selectbox("Select Target Asset (Stock A)", sorted(df_uni["Ticker"].unique()), index=0)
        with col_b:
            ticker_b = st.selectbox("Select Benchmark Peer (Stock B)", sorted(df_uni["Ticker"].unique()), index=1)

        row_a = df_uni[df_uni["Ticker"] == ticker_a].iloc[0]
        row_b = df_uni[df_uni["Ticker"] == ticker_b].iloc[0]

        comparison_data = {
            "Analytical Attribute (Clean Name)": [
                "Company Name", 
                "GICS Sector Group", 
                "Piotroski F-Score (1-9)", 
                "Beneish Accrual M-Score", 
                "Operating Return (EBIT / TEV)", 
                "Free Cash Flow Yield", 
                "Historical ROA (Average)"
            ],
            f"Stock A: {ticker_a}": [
                row_a["Company"], 
                row_a["Sector"], 
                f"{row_a['F_Score']:.1f}", 
                f"{row_a['M_Score']:.2f}", 
                f"{row_a['EBIT_TEV']*100:.2f}%", 
                f"{row_a['FCF_Yield']*100:.2f}%", 
                f"{row_a['ROA_Avg']*100:.2f}%"
            ],
            f"Stock B: {ticker_b}": [
                row_b["Company"], 
                row_b["Sector"], 
                f"{row_b['F_Score']:.1f}", 
                f"{row_b['M_Score']:.2f}", 
                f"{row_b['EBIT_TEV']*100:.2f}%", 
                f"{row_b['FCF_Yield']*100:.2f}%", 
                f"{row_b['ROA_Avg']*100:.2f}%"
            ]
        }
        st.table(pd.DataFrame(comparison_data))

    with tab4:
        st.subheader("Sector Valuation Dispersion & Weighting Stress Tester")
        
        st.markdown("""
        <div class="explanation-box">
            <strong>Stress-Test your threshold rules:</strong> Adjust standard metrics to filter companies, 
            measuring dispersion and evaluating simulated cohort sizing and metrics performance dynamically.
        </div>
        """, unsafe_allow_html=True)

        fig_box = px.box(
            df_uni,
            x="Sector",
            y="EBIT_TEV",
            color="Sector",
            title="EBIT / TEV Operating Yield Dispersion Across GICS Sectors",
            labels={"EBIT_TEV": "EBIT / TEV Operating Yield"}
        )
        st.plotly_chart(fig_box, use_container_width=True)

        st.markdown("#### Stressed Threshold Sensitivity Engine")
        cutoff_f = st.slider("Minimum Required Piotroski F-Score Cutoff", 1, 9, 6)

        stressed_portfolio = df_uni[df_uni["F_Score"] >= cutoff_f]
        st.success(f"🎯 Filter Applied: {len(stressed_portfolio)} companies survive this constraint. Expected Portfolio Forward return is {stressed_portfolio['Ret_12M'].mean()*100:.2f}%")

    with tab5:
        st.subheader("Reporting-to-Formation Chronological Backtest")
        
        st.markdown("""
        <div class="explanation-box">
            <strong>Chronological Historical Validation:</strong> Review the performance of simulated investment cohorts formed using historical data 
            points compared against actual forward 12-month metrics to trace overall factor consistency.
        </div>
        """, unsafe_allow_html=True)

        hist_timeline = df_hist.groupby("FY_End")["Ret_12M"].mean().reset_index()
        fig_hist = px.line(
            hist_timeline,
            x="FY_End",
            y="Ret_12M",
            title="Equal-Weighted GICS Cohort Historical Returns Over Time",
            labels={"Ret_12M": "Average Forward 12M Return", "FY_End": "Fiscal Year End"}
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Transparency grid explaining any possible missing parameters
        st.markdown("#### Data Completeness & Statement Transparency Grid")
        st.table({
            "Factor Metric Item": ["Altman Z-Score", "Beneish M-Score", "Piotroski F-Score", "Forward Returns"],
            "Unavailability Driver & Analysis Context": [
                "Unreported balance sheet items (working capital / liabilities) during standard reporting cycle.",
                "Missing prior comparative reporting periods, preventing year-over-year balance sheet analysis.",
                "Incomplete statement cash flow operating lines (missing cash from operations).",
                "Insufficient duration window following the filing date or missing price coverage in yfinance."
            ]
        })

except Exception as e:
    st.error(f"Database Pipeline error occurred: {e}")
