import json
import os

def create_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)

def md_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}

def code_cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [source]}

# --- 1. Data Understanding Notebook ---
nb1_cells = [
    md_cell("# Data Understanding and Initial Exploration\n\nIn this notebook, we load the raw supply chain data and explore its structure, data types, and basic statistics."),
    code_cell("import pandas as pd\nimport numpy as np\nimport warnings\nwarnings.filterwarnings('ignore')\n\n# Load dataset\ndf = pd.read_csv('../dataset/raw_data/supply_chain_data.csv')\ndf.head()"),
    md_cell("### Dataset Information\nLet's check the shape and data types."),
    code_cell("print(f'Dataset Shape: {df.shape}')\ndf.info()"),
    md_cell("### Basic Statistics\nCheck the summary statistics of the numeric features."),
    code_cell("df.describe().T"),
    md_cell("### Missing Values\nIdentify missing values in the dataset."),
    code_cell("missing_values = df.isnull().sum()\nprint(missing_values[missing_values > 0])")
]

# --- 2. Preprocessing Notebook ---
nb2_cells = [
    md_cell("# Data Preprocessing & Feature Engineering\n\nHere we handle missing values, encode categorical variables, and perform feature engineering."),
    code_cell("import pandas as pd\nimport sys\nsys.path.append('../')\nfrom src.preprocessing import load_data, full_preprocessing_pipeline\n\n# Load data\ndf = load_data('../dataset/raw_data/supply_chain_data.csv')\ndf.head()"),
    md_cell("### Applying the Preprocessing Pipeline\nThe pipeline handles:\n1. Missing value imputation (Median for numeric, Mode for categorical)\n2. Date feature extraction (Year, Month, DayOfWeek, Quarter)\n3. Label encoding for categorical variables"),
    code_cell("df_encoded, encoders = full_preprocessing_pipeline(df)\n\n# Save processed data\ndf_encoded.to_csv('../dataset/processed_data/supply_chain_processed.csv', index=False)\ndf_encoded.head()"),
    md_cell("### Verify Cleaning\nLet's ensure no missing values remain."),
    code_cell("print('Missing values after cleaning:', df_encoded.isnull().sum().sum())")
]

# --- 3. Visualization Notebook ---
nb3_cells = [
    md_cell("# Exploratory Data Analysis & Modeling\n\nWe will visualize demand trends and run our forecasting models."),
    code_cell("import pandas as pd\nimport sys\nsys.path.append('../')\nfrom src.analysis import plot_demand_trends, plot_correlation_heatmap, plot_warehouse_demand, plot_inventory_analysis\nfrom src.model import prepare_data_for_modeling, train_and_evaluate_models, plot_forecast_vs_actual\n\n# Load raw data for visualization\ndf_raw = pd.read_csv('../dataset/raw_data/supply_chain_data.csv')\n# Load processed data for modeling\ndf_processed = pd.read_csv('../dataset/processed_data/supply_chain_processed.csv')"),
    md_cell("## 1. Visualizations\n### Monthly Demand Trends"),
    code_cell("plot_demand_trends(df_raw, save_dir='../outputs/graphs')\nplot_demand_trends(df_raw) # Show inline"),
    md_cell("### Correlation Heatmap"),
    code_cell("plot_correlation_heatmap(df_processed, save_dir='../outputs/graphs')\nplot_correlation_heatmap(df_processed)"),
    md_cell("### Demand by Warehouse"),
    code_cell("plot_warehouse_demand(df_raw, save_dir='../outputs/graphs')\nplot_warehouse_demand(df_raw)"),
    md_cell("## 2. Demand Forecasting Models\nWe compare Linear Regression, Random Forest, and XGBoost."),
    code_cell("X_train, X_test, y_train, y_test = prepare_data_for_modeling(df_processed)\nresults_df, models = train_and_evaluate_models(X_train, X_test, y_train, y_test)\nresults_df.to_csv('../outputs/results/model_comparison.csv', index=False)\nresults_df"),
    md_cell("### Forecast vs Actual (XGBoost)\nLet's visualize how well XGBoost predicted the demand."),
    code_cell("xgb_pred = models['XGBoost'].predict(X_test)\nplot_forecast_vs_actual(y_test, xgb_pred, 'XGBoost', save_dir='../outputs/graphs')\nplot_forecast_vs_actual(y_test, xgb_pred, 'XGBoost')")
]

if __name__ == '__main__':
    os.makedirs('../notebooks', exist_ok=True)
    create_notebook('../notebooks/1_data_understanding.ipynb', nb1_cells)
    create_notebook('../notebooks/2_preprocessing.ipynb', nb2_cells)
    create_notebook('../notebooks/3_visualization_and_modeling.ipynb', nb3_cells)
    print("Notebooks created successfully.")
