import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

def prepare_data_for_modeling(df, target_col='Demand_Quantity'):
    """Split data into training and testing sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def evaluate_model(y_true, y_pred, model_name="Model"):
    """Calculate and return evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    print(f"--- {model_name} Performance ---")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.4f}\n")
    
    return {'Model': model_name, 'MAE': mae, 'RMSE': rmse, 'R2': r2}

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare them."""
    results = []
    trained_models = {}
    
    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    results.append(evaluate_model(y_test, lr_pred, "Linear Regression"))
    trained_models['Linear Regression'] = lr
    
    # 2. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results.append(evaluate_model(y_test, rf_pred, "Random Forest"))
    trained_models['Random Forest'] = rf
    
    # 3. XGBoost
    xgbr = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1, random_state=42)
    xgbr.fit(X_train, y_train)
    xgb_pred = xgbr.predict(X_test)
    results.append(evaluate_model(y_test, xgb_pred, "XGBoost"))
    trained_models['XGBoost'] = xgbr
    
    results_df = pd.DataFrame(results)
    return results_df, trained_models

def plot_forecast_vs_actual(y_true, y_pred, model_name, save_dir=None):
    """Plot actual vs predicted values."""
    plt.figure(figsize=(10, 6))
    
    # Taking a subset to make the plot readable
    subset_true = y_true.values[:100]
    subset_pred = y_pred[:100]
    
    plt.plot(subset_true, label='Actual Demand', marker='o', linestyle='-', alpha=0.7)
    plt.plot(subset_pred, label=f'Predicted Demand ({model_name})', marker='x', linestyle='--', alpha=0.7)
    
    plt.title(f'Actual vs Predicted Demand: {model_name} (First 100 samples)', fontsize=14)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Demand Quantity', fontsize=12)
    plt.legend()
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'forecast_vs_actual_{model_name.replace(" ", "_")}.png'), bbox_inches='tight')
        plt.close()
    else:
        plt.show()
