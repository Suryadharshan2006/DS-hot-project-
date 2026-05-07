import pandas as pd
import matplotlib.pyplot as plt
import seaborn as plt_sns
import os

def set_style():
    """Set the visualization style."""
    plt_sns.set_theme(style="whitegrid", palette="muted")

def plot_demand_trends(df, save_dir=None):
    """Plot monthly demand trends over time."""
    set_style()
    plt.figure(figsize=(12, 6))
    
    # Need to group by Year and Month
    df['Sales_Date'] = pd.to_datetime(df['Sales_Date'])
    monthly_demand = df.set_index('Sales_Date').resample('M')['Demand_Quantity'].sum()
    
    plt.plot(monthly_demand.index, monthly_demand.values, marker='o', linestyle='-', linewidth=2)
    plt.title('Total Monthly Demand Quantity Over Time', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Total Demand', fontsize=12)
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'demand_trends.png'), bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_correlation_heatmap(df, save_dir=None):
    """Plot correlation heatmap of numeric features."""
    set_style()
    plt.figure(figsize=(10, 8))
    
    numeric_df = df.select_dtypes(include=['float64', 'int64', 'int32'])
    corr = numeric_df.corr()
    
    plt_sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap', fontsize=16)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'correlation_heatmap.png'), bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_warehouse_demand(df, save_dir=None):
    """Plot total demand by warehouse."""
    set_style()
    plt.figure(figsize=(10, 6))
    
    warehouse_demand = df.groupby('Warehouse')['Demand_Quantity'].sum().reset_index()
    warehouse_demand = warehouse_demand.sort_values('Demand_Quantity', ascending=False)
    
    plt_sns.barplot(data=warehouse_demand, x='Warehouse', y='Demand_Quantity', palette='viridis')
    plt.title('Total Demand by Warehouse', fontsize=16)
    plt.xlabel('Warehouse', fontsize=12)
    plt.ylabel('Total Demand', fontsize=12)
    plt.xticks(rotation=45)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'warehouse_demand.png'), bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_inventory_analysis(df, save_dir=None):
    """Plot inventory levels vs Demand."""
    set_style()
    plt.figure(figsize=(10, 6))
    
    plt_sns.scatterplot(data=df, x='Inventory_Levels', y='Demand_Quantity', alpha=0.5)
    plt.title('Inventory Levels vs Demand Quantity', fontsize=16)
    plt.xlabel('Inventory Levels', fontsize=12)
    plt.ylabel('Demand Quantity', fontsize=12)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'inventory_analysis.png'), bbox_inches='tight')
        plt.close()
    else:
        plt.show()
