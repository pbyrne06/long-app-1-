import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(layout="wide", page_title="Long Analysis Investment App")

st.title("– ACCT 3343 Long Analysis App –")
st.markdown("This application analyzes academic & accounting metrics for the generated stock universe.")

# Load Data
@st.cache_data
def load_data():
    uni = pd.read_csv("universe.csv")
    hist = pd.read_csv("history.csv")
    return uni, hist

try:
    df_uni, df_hist = load_data()
    
    # Sidebar Filters
    st.sidebar.header("Filter Options")
    sectors = ["All"] + list(df_uni["Sector"].unique())
    selected_sector = st.sidebar.selectbox("Select Sector", sectors)
    
    filtered_df = df_uni if selected_sector == "All" else df_uni[df_uni["Sector"] == selected_sector]
    
    # Summary Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Tickers", len(filtered_df))
    col2.metric("Avg F-Score", f"{filtered_df['F_Score'].mean():.1f}" if 'F_Score' in filtered_df else "N/A")
    col3.metric("Avg EBIT/TEV", f"{filtered_df['EBIT_TEV'].mean()*100:.1f}%" if 'EBIT_TEV' in filtered_df else "N/A")
    col4.metric("Avg FCF Yield", f"{filtered_df['FCF_Yield'].mean()*100:.1f}%" if 'FCF_Yield' in filtered_df else "N/A")
    
    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["Stock Screener", "Financial Strength & Risks", "Historical Trends"])
    
    with tab1:
        st.subheader("Interactive Screener Table")
        cols_to_show = ["Ticker", "Company", "Sector", "EBIT_TEV", "FCF_Yield", "F_Score", "M_Score"]
        st.dataframe(filtered_df[cols_to_show].style.format({
            "EBIT_TEV": "{:.2%}",
            "FCF_Yield": "{:.2%}",
            "M_Score": "{:.2f}"
        }))
        
    with tab2:
        st.subheader("Accounting Quality & Risk Mapping")
        # Beneish vs Piotroski Scatter
        fig = px.scatter(
            filtered_df, 
            x="M_Score", 
            y="F_Score", 
            text="Ticker",
            hover_name="Company",
            title="Beneish M-Score (Risk < -1.78) vs Piotroski F-Score (Strength > 7)",
            labels={"M_Score": "Beneish M-Score (Earnings Manipulation Risk)", "F_Score": "Piotroski F-Score (Financial Strength)"}
        )
        # Guidelines
        fig.add_vline(x=-1.78, line_dash="dash", line_color="red", annotation_text="Manipulation Risk Limit")
        fig.update_traces(textposition='top center')
        st.plotly_chart(fig, use_container_width=True)
        
    with tab3:
        st.subheader("Multi-Year History Analysis")
        ticker_choice = st.selectbox("Select Ticker to View History", df_hist["Ticker"].unique())
        ticker_hist = df_hist[df_hist["Ticker"] == ticker_choice].sort_values("FY_End")
        st.line_chart(ticker_hist.set_index("FY_End")[["ROA", "Gross_Margin"]])
        
except Exception as e:
    st.warning("Error loading dataset. Please make sure data files are updated in the repository!")
    st.error(str(e))
