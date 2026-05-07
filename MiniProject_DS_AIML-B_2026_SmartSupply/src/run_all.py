import sys
import os
import pandas as pd
from preprocessing import full_preprocessing_pipeline
from analysis import plot_demand_trends, plot_correlation_heatmap, plot_warehouse_demand, plot_inventory_analysis
from model import prepare_data_for_modeling, train_and_evaluate_models, plot_forecast_vs_actual

def run_pipeline():
    for d in ['../dataset/processed_data', '../outputs/graphs', '../outputs/results']:
        os.makedirs(d, exist_ok=True)
    print("Loading data...")
    df = pd.read_csv('../dataset/raw_data/supply_chain_data.csv')
    
    print("Generating visualizations...")
    plot_demand_trends(df, save_dir='../outputs/graphs')
    plot_warehouse_demand(df, save_dir='../outputs/graphs')
    plot_inventory_analysis(df, save_dir='../outputs/graphs')
    
    print("Preprocessing data...")
    df_processed, _ = full_preprocessing_pipeline(df)
    df_processed.to_csv('../dataset/processed_data/supply_chain_processed.csv', index=False)
    
    plot_correlation_heatmap(df_processed, save_dir='../outputs/graphs')
    
    print("Training models...")
    X_train, X_test, y_train, y_test = prepare_data_for_modeling(df_processed)
    results_df, models = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    print("Saving results...")
    results_df.to_csv('../outputs/results/model_comparison.csv', index=False)
    
    print("Plotting forecast vs actual...")
    xgb_pred = models['XGBoost'].predict(X_test)
    plot_forecast_vs_actual(y_test, xgb_pred, 'XGBoost', save_dir='../outputs/graphs')
    
    print("Pipeline complete!")

if __name__ == '__main__':
    run_pipeline()
