import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_mock_data(num_records=5000):
    np.random.seed(42)
    
    # Generate dates over the past 2 years
    end_date = datetime.today()
    start_date = end_date - timedelta(days=730)
    dates = [start_date + timedelta(days=int(np.random.randint(0, 730))) for _ in range(num_records)]
    
    # Categories and Warehouses
    categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Beauty', 'Sports']
    warehouses = ['Warehouse_North', 'Warehouse_South', 'Warehouse_East', 'Warehouse_West']
    regions = ['North', 'South', 'East', 'West']
    suppliers = ['Supplier_A', 'Supplier_B', 'Supplier_C', 'Supplier_D']
    
    # Generate Data
    data = {
        'Product_ID': [f'PRD_{np.random.randint(1000, 2000)}' for _ in range(num_records)],
        'Product_Category': np.random.choice(categories, num_records),
        'Warehouse': np.random.choice(warehouses, num_records),
        'Region': np.random.choice(regions, num_records),
        'Sales_Date': dates,
        'Inventory_Levels': np.random.randint(50, 1000, num_records),
        'Shipping_Time': np.random.randint(1, 14, num_records),
        'Transportation_Cost': np.round(np.random.uniform(10.0, 500.0), 2),
        'Supplier_Information': np.random.choice(suppliers, num_records),
    }
    
    # Demand Quantity (correlated with some factors)
    df = pd.DataFrame(data)
    
    # Add seasonal effect and some noise to Demand Quantity
    df['Sales_Date'] = pd.to_datetime(df['Sales_Date'])
    df['Month'] = df['Sales_Date'].dt.month
    
    # Base demand
    demand = np.random.normal(100, 30, num_records)
    
    # Seasonality (e.g., higher in November/December)
    demand += np.where(df['Month'].isin([11, 12]), 50, 0)
    
    # Category effect
    category_effect = {'Electronics': 20, 'Clothing': 40, 'Home & Kitchen': 10, 'Beauty': 30, 'Sports': 5}
    demand += df['Product_Category'].map(category_effect)
    
    df['Demand_Quantity'] = np.clip(demand, a_min=10, a_max=None).astype(int)
    
    # Drop temp Month column
    df = df.drop(columns=['Month'])
    
    # Introduce some missing values for realistic data cleaning
    df.loc[np.random.choice(df.index, 50), 'Transportation_Cost'] = np.nan
    df.loc[np.random.choice(df.index, 30), 'Shipping_Time'] = np.nan
    
    return df

if __name__ == "__main__":
    print("Generating mock supply chain data...")
    df = generate_mock_data()
    
    # Create directory if it doesn't exist
    output_dir = '../dataset/raw_data'
    os.makedirs(output_dir, exist_ok=True)
    
    # Save to CSV
    output_path = os.path.join(output_dir, 'supply_chain_data.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully saved to: {output_path}")
