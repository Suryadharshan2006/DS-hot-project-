import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(file_path):
    """Load dataset from the specified path."""
    return pd.read_csv(file_path)

def clean_data(df):
    """Handle missing values and clean data."""
    # Fill missing numeric values with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    # Fill missing categorical values with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    return df

def extract_date_features(df, date_col='Sales_Date'):
    """Extract useful features from datetime columns."""
    df[date_col] = pd.to_datetime(df[date_col])
    df['Year'] = df[date_col].dt.year
    df['Month'] = df[date_col].dt.month
    df['DayOfWeek'] = df[date_col].dt.dayofweek
    df['Quarter'] = df[date_col].dt.quarter
    
    # Drop the original date column
    return df.drop(columns=[date_col])

def encode_features(df):
    """Label encode categorical columns."""
    label_encoders = {}
    cat_cols = ['Product_Category', 'Warehouse', 'Region', 'Supplier_Information']
    
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        
    # Product_ID is high cardinality, typically we might drop it or use target encoding
    # For this project, we'll drop it to avoid over-complicating the model
    if 'Product_ID' in df.columns:
        df = df.drop(columns=['Product_ID'])
        
    return df, label_encoders

def scale_features(X_train, X_test):
    """Standardize numeric features."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    return X_train_scaled, X_test_scaled, scaler

def full_preprocessing_pipeline(df):
    """Run the complete preprocessing pipeline."""
    df_clean = clean_data(df.copy())
    df_features = extract_date_features(df_clean)
    df_encoded, encoders = encode_features(df_features)
    
    return df_encoded, encoders
