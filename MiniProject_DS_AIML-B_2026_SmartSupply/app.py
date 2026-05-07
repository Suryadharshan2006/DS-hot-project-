import streamlit as st
import pandas as pd
import os
from PIL import Image

st.set_page_config(page_title="SmartSupply Dashboard", layout="wide")

st.title("📦 SmartSupply: Supply Chain Demand Forecasting")
st.markdown("Welcome to the SmartSupply Dashboard! Here you can explore the dataset, view demand trends, and analyze model performance.")

# Load Data
@st.cache_data
def load_data():
    raw_path = "../dataset/raw_data/supply_chain_data.csv"
    processed_path = "../dataset/processed_data/supply_chain_processed.csv"
    if os.path.exists(raw_path) and os.path.exists(processed_path):
        return pd.read_csv(raw_path), pd.read_csv(processed_path)
    return None, None

df_raw, df_processed = load_data()

if df_raw is not None:
    st.header("📊 Data Exploration")
    st.dataframe(df_raw.head())
    
    st.header("📈 Visualizations")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demand Trends")
        img_path = "../outputs/graphs/demand_trends.png"
        if os.path.exists(img_path):
            st.image(Image.open(img_path), use_column_width=True)
            
        st.subheader("Correlation Heatmap")
        img_path2 = "../outputs/graphs/correlation_heatmap.png"
        if os.path.exists(img_path2):
            st.image(Image.open(img_path2), use_column_width=True)

    with col2:
        st.subheader("Warehouse Demand")
        img_path3 = "../outputs/graphs/warehouse_demand.png"
        if os.path.exists(img_path3):
            st.image(Image.open(img_path3), use_column_width=True)
            
        st.subheader("Forecast vs Actual (XGBoost)")
        img_path4 = "../outputs/graphs/forecast_vs_actual_XGBoost.png"
        if os.path.exists(img_path4):
            st.image(Image.open(img_path4), use_column_width=True)

    st.header("🤖 Model Performance")
    results_path = "../outputs/results/model_comparison.csv"
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        st.dataframe(results_df)

else:
    st.error("Data files not found. Please ensure the pipeline has been run successfully.")
