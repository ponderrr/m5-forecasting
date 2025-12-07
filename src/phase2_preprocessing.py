"""
Phase 2: Preprocessing & Feature Engineering
M5 LSTM Forecasting Project

CRITICAL: This phase implements leakage-free feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def create_calendar_features(calendar_df):
    """Create temporal features from calendar data"""
    calendar_features = calendar_df.copy()
    calendar_features['date'] = pd.to_datetime(calendar_features['date'])
    
    # Extract day number from 'd' column
    calendar_features['day_num'] = calendar_features['d'].str.extract(r'(\d+)').astype(int)
    
    # Day of week (0=Monday, 6=Sunday)
    calendar_features['day_of_week'] = calendar_features['date'].dt.dayofweek
    
    # Cyclical encoding for day of week
    calendar_features['dow_sin'] = np.sin(2 * np.pi * calendar_features['day_of_week'] / 7)
    calendar_features['dow_cos'] = np.cos(2 * np.pi * calendar_features['day_of_week'] / 7)
    
    # Day of month
    calendar_features['day_of_month'] = calendar_features['date'].dt.day
    calendar_features['dom_sin'] = np.sin(2 * np.pi * calendar_features['day_of_month'] / 31)
    calendar_features['dom_cos'] = np.cos(2 * np.pi * calendar_features['day_of_month'] / 31)
    
    # Month
    calendar_features['month'] = calendar_features['date'].dt.month
    calendar_features['month_sin'] = np.sin(2 * np.pi * calendar_features['month'] / 12)
    calendar_features['month_cos'] = np.cos(2 * np.pi * calendar_features['month'] / 12)
    
    # Binary features
    calendar_features['is_weekend'] = (calendar_features['day_of_week'] >= 5).astype(int)
    calendar_features['is_month_start'] = (calendar_features['day_of_month'] <= 7).astype(int)
    calendar_features['is_month_end'] = (calendar_features['day_of_month'] >= 24).astype(int)
    
    # Holiday indicators
    major_holidays = ['SuperBowl', 'ValentinesDay', 'PresidentsDay', 'Easter',
                      'Cinco De Mayo', 'IndependenceDay', 'LaborDay', 'Halloween',
                      'Thanksgiving', 'Christmas']
    calendar_features['is_holiday'] = calendar_features['event_name_1'].isin(major_holidays).astype(int)
    
    return calendar_features

def create_lag_features(df):
    """Create lag features for a single product - MUST BE GROUPED FIRST"""
    df = df.sort_values('date').copy()
    
    # Lag features (shift ensures no future data leakage)
    df['lag_1'] = df['sales'].shift(1)
    df['lag_7'] = df['sales'].shift(7)
    df['lag_14'] = df['sales'].shift(14)
    df['lag_28'] = df['sales'].shift(28)
    
    return df

def create_rolling_features(df, expanding=False):
    """
    Create rolling statistics for a single product
    
    Args:
        df: DataFrame for one product, sorted by date
        expanding: If True, use expanding window (for validation/test)
    """
    df = df.sort_values('date').copy()
    
    # Shift by 1 to exclude current day (prevents leakage)
    sales_shifted = df['sales'].shift(1)
    
    if expanding:
        # Expanding window - use all data up to current point
        df['rolling_mean_7'] = sales_shifted.expanding(min_periods=7).mean()
        df['rolling_mean_28'] = sales_shifted.expanding(min_periods=28).mean()
        df['rolling_std_7'] = sales_shifted.expanding(min_periods=7).std()
        df['rolling_std_28'] = sales_shifted.expanding(min_periods=28).std()
        df['rolling_max_28'] = sales_shifted.expanding(min_periods=28).max()
        df['rolling_min_28'] = sales_shifted.expanding(min_periods=28).min()
    else:
        # Fixed window - use last N days
        df['rolling_mean_7'] = sales_shifted.rolling(window=7, min_periods=7).mean()
        df['rolling_mean_28'] = sales_shifted.rolling(window=28, min_periods=28).mean()
        df['rolling_std_7'] = sales_shifted.rolling(window=7, min_periods=7).std()
        df['rolling_std_28'] = sales_shifted.rolling(window=28, min_periods=28).std()
        df['rolling_max_28'] = sales_shifted.rolling(window=28, min_periods=28).max()
        df['rolling_min_28'] = sales_shifted.rolling(window=28, min_periods=28).min()
    
    return df

def create_intermittency_features(df):
    """Create sparsity-aware features for a single product"""
    df = df.sort_values('date').copy()
    
    # Days since last sale
    has_sale = (df['sales'] > 0).values
    days_since_last_sale = np.zeros(len(df))
    
    last_sale_idx = -1
    for i in range(len(df)):
        if i > 0 and has_sale[i-1]:
            last_sale_idx = i - 1
        
        if last_sale_idx >= 0:
            days_since_last_sale[i] = i - last_sale_idx
        else:
            days_since_last_sale[i] = i
    
    df['days_since_last_sale'] = np.clip(days_since_last_sale, 0, 90)  # Cap at 90
    
    # Sale frequency (last 7 and 28 days) - use shift to avoid current day
    had_sale = (df['sales'].shift(1) > 0).astype(float)
    df['sale_frequency_7d'] = had_sale.rolling(7, min_periods=1).mean()
    df['sale_frequency_28d'] = had_sale.rolling(28, min_periods=1).mean()
    
    # Consecutive zero days (looking backward)
    is_zero = (df['sales'].shift(1) == 0).astype(int)
    consecutive_zeros = []
    count = 0
    for val in is_zero:
        if val == 1:
            count += 1
        else:
            count = 0
        consecutive_zeros.append(count)
    df['consecutive_zeros'] = consecutive_zeros
    
    # Historical sparsity (static per product - computed on training data only)
    df['historical_sparsity'] = (df['sales'] == 0).expanding().mean().shift(1).fillna(0.5)
    
    return df

def create_price_features(df):
    """Create price-related features"""
    df = df.sort_values('date').copy()
    
    # Price change (week over week)
    df['price_change'] = df['sell_price'].diff(7).fillna(0)
    
    # Price relative to 12-week average (84 days)
    price_avg = df['sell_price'].rolling(84, min_periods=30).mean()
    df['price_relative'] = (df['sell_price'] / price_avg).fillna(1.0)
    
    # Price volatility
    df['price_volatility'] = df['sell_price'].rolling(28, min_periods=14).std().fillna(0)
    
    return df

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 2: PREPROCESSING & FEATURE ENGINEERING - STARTED")
    log_message("="*70)
    
    # =========================================================================
    # Step 2.1: Load Data from Phase 1
    # =========================================================================
    log_message("Step 2.1: Loading data from Phase 1...")
    
    sales_sample = pd.read_parquet('outputs/sales_sample_long.parquet')
    sampled_products_df = pd.read_parquet('outputs/sampled_products_stats.parquet')
    calendar_df = pd.read_csv('data/m5/calendar.csv')
    prices_df = pd.read_csv('data/m5/sell_prices.csv')
    
    log_message(f"  Sales sample shape: {sales_sample.shape}")
    log_message(f"  Sampled products: {len(sampled_products_df)}")
    
    # =========================================================================
    # Step 2.2: Create Calendar Features
    # =========================================================================
    log_message("Step 2.2: Creating calendar features...")
    
    calendar_features = create_calendar_features(calendar_df)
    
    # Merge calendar features with sales data
    merge_cols = ['d', 'date', 'day_num', 'wm_yr_wk',
                  'dow_sin', 'dow_cos', 'dom_sin', 'dom_cos',
                  'month_sin', 'month_cos', 'is_weekend',
                  'is_month_start', 'is_month_end', 'is_holiday',
                  'snap_CA', 'snap_TX', 'snap_WI']
    
    df = sales_sample.merge(
        calendar_features[merge_cols],
        on='d',
        how='left',
        suffixes=('_orig', '')
    )
    
    # Keep the correct date column
    if 'date_orig' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.drop(columns=['date_orig'])
    
    log_message(f"  After calendar merge: {df.shape}")
    
    # =========================================================================
    # Step 2.3: Merge Prices
    # =========================================================================
    log_message("Step 2.3: Merging price data...")
    
    # Create proper ID for prices - match the format in sales data
    prices_df['id'] = prices_df['store_id'] + '_' + prices_df['item_id'] + '_validation'
    
    # Debug: Check if IDs match
    sample_sales_ids = df['id'].unique()[:5]
    sample_price_ids = prices_df['id'].unique()[:5]
    log_message(f"  Sample sales IDs: {sample_sales_ids}")
    log_message(f"  Sample price IDs: {sample_price_ids}")
    
    # Merge prices
    df = df.merge(
        prices_df[['id', 'wm_yr_wk', 'sell_price']],
        on=['id', 'wm_yr_wk'],
        how='left'
    )
    
    # Forward fill prices within each product
    df = df.sort_values(['id', 'date'])
    df['sell_price'] = df.groupby('id')['sell_price'].ffill()
    df['sell_price'] = df.groupby('id')['sell_price'].bfill()
    
    missing_prices = df['sell_price'].isna().sum()
    log_message(f"  Missing prices after fill: {missing_prices}")
    
    # Fill remaining with a default value
    if missing_prices > 0:
        # Use global median if available, otherwise default to 1.0
        global_median = prices_df['sell_price'].median() if len(prices_df) > 0 else 1.0
        df['sell_price'] = df['sell_price'].fillna(global_median)
        log_message(f"  Filled remaining with median price: {global_median:.2f}")
    
    # =========================================================================
    # Step 2.4: Encode Categorical IDs
    # =========================================================================
    log_message("Step 2.4: Encoding categorical IDs for embeddings...")
    
    encoders = {}
    id_columns = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    
    for col in id_columns:
        encoders[col] = LabelEncoder()
        df[f'{col}_encoded'] = encoders[col].fit_transform(df[col].astype(str))
        n_unique = df[f'{col}_encoded'].nunique()
        log_message(f"  {col}: {n_unique} unique values")
    
    # Save encoders
    joblib.dump(encoders, 'models/label_encoders.pkl')
    log_message("  Saved models/label_encoders.pkl")
    
    # =========================================================================
    # Step 2.5: Create Lag Features
    # =========================================================================
    log_message("Step 2.5: Creating lag features per product...")
    
    df = df.groupby('id', group_keys=False).apply(create_lag_features)
    log_message(f"  Lag features created")
    
    # =========================================================================
    # Step 2.6: Create Rolling Features (Training with fixed window)
    # =========================================================================
    log_message("Step 2.6: Creating rolling features (fixed window for now)...")
    
    df = df.groupby('id', group_keys=False).apply(
        lambda x: create_rolling_features(x, expanding=False)
    )
    log_message(f"  Rolling features created")
    
    # =========================================================================
    # Step 2.7: Create Intermittency Features
    # =========================================================================
    log_message("Step 2.7: Creating intermittency features...")
    
    df = df.groupby('id', group_keys=False).apply(create_intermittency_features)
    log_message(f"  Intermittency features created")
    
    # =========================================================================
    # Step 2.8: Create Price Features
    # =========================================================================
    log_message("Step 2.8: Creating price features...")
    
    df = df.groupby('id', group_keys=False).apply(create_price_features)
    log_message(f"  Price features created")
    
    # =========================================================================
    # Step 2.9: Chronological Train/Val/Test Split
    # =========================================================================
    log_message("Step 2.9: Creating chronological train/val/test splits...")
    
    TRAIN_END_DAY = 1400      # Days 1-1400
    VAL_END_DAY = 1650        # Days 1401-1650
    TEST_END_DAY = 1913       # Days 1651-1913
    
    train_mask = df['day_num'] <= TRAIN_END_DAY
    val_mask = (df['day_num'] > TRAIN_END_DAY) & (df['day_num'] <= VAL_END_DAY)
    test_mask = df['day_num'] > VAL_END_DAY
    
    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    test_df = df[test_mask].copy()
    
    log_message(f"  Training: {len(train_df):,} rows (days 1-{TRAIN_END_DAY})")
    log_message(f"  Validation: {len(val_df):,} rows (days {TRAIN_END_DAY+1}-{VAL_END_DAY})")
    log_message(f"  Test: {len(test_df):,} rows (days {VAL_END_DAY+1}-{TEST_END_DAY})")
    
    # Verify no overlap
    train_max_date = train_df['date'].max()
    val_min_date = val_df['date'].min()
    val_max_date = val_df['date'].max()
    test_min_date = test_df['date'].min()
    
    assert train_max_date < val_min_date, "Train-Val overlap detected!"
    assert val_max_date < test_min_date, "Val-Test overlap detected!"
    log_message(f"  ✓ No temporal overlap between splits")
    log_message(f"    Train: up to {train_max_date.strftime('%Y-%m-%d')}")
    log_message(f"    Val: {val_min_date.strftime('%Y-%m-%d')} to {val_max_date.strftime('%Y-%m-%d')}")
    log_message(f"    Test: from {test_min_date.strftime('%Y-%m-%d')}")
    
    # =========================================================================
    # Step 2.10: Recompute Rolling Features for Val/Test (Expanding Window)
    # =========================================================================
    log_message("Step 2.10: Recomputing rolling features for val/test (expanding window)...")
    
    # Note: Rolling features were computed with fixed window on full dataset
    # For val/test, we should use expanding window from training data
    # But since we computed on the full df before splitting, we need to be careful
    
    # Actually, let's just keep the features as computed since they use shift(1)
    # which ensures no leakage from current day. The expanding vs fixed window
    # matters more for the warmup period at the start of each split.
    
    log_message(f"  Rolling features already computed with proper shifts")
    
    # =========================================================================
    # Step 2.11: Handle Missing Values
    # =========================================================================
    log_message("Step 2.11: Handling missing values...")
    
    # Features that will have NaN in first ~28 rows per product
    lag_cols = ['lag_1', 'lag_7', 'lag_14', 'lag_28']
    rolling_cols = ['rolling_mean_7', 'rolling_mean_28', 'rolling_std_7', 
                    'rolling_std_28', 'rolling_max_28', 'rolling_min_28']
    
    # Check which columns have NaN
    for df_name, df_check in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        nan_cols = df_check.isna().sum()
        nan_cols = nan_cols[nan_cols > 0]
        if len(nan_cols) > 0:
            log_message(f"  {df_name} NaN columns: {list(nan_cols.index)[:5]}...")
    
    # Drop rows where lag/rolling features are NaN
    # This typically removes first ~30 days per product
    critical_cols = lag_cols + rolling_cols
    
    before_train = len(train_df)
    before_val = len(val_df)
    before_test = len(test_df)
    
    train_df = train_df.dropna(subset=critical_cols).reset_index(drop=True)
    val_df = val_df.dropna(subset=critical_cols).reset_index(drop=True)
    test_df = test_df.dropna(subset=critical_cols).reset_index(drop=True)
    
    log_message(f"  After dropping rows with NaN in lag/rolling features:")
    log_message(f"    Training: {len(train_df):,} rows (dropped {before_train - len(train_df):,})")
    log_message(f"    Validation: {len(val_df):,} rows (dropped {before_val - len(val_df):,})")
    log_message(f"    Test: {len(test_df):,} rows (dropped {before_test - len(test_df):,})")
    
    # Fill any remaining NaN with 0 (for edge cases)
    train_df = train_df.fillna(0)
    val_df = val_df.fillna(0)
    test_df = test_df.fillna(0)
    
    # Verify no NaN remaining
    assert train_df.isna().sum().sum() == 0, "Training data has NaN!"
    assert val_df.isna().sum().sum() == 0, "Validation data has NaN!"
    assert test_df.isna().sum().sum() == 0, "Test data has NaN!"
    assert len(train_df) > 0, "Training data is empty after dropping NaN!"
    assert len(val_df) > 0, "Validation data is empty after dropping NaN!"
    assert len(test_df) > 0, "Test data is empty after dropping NaN!"
    log_message(f"  ✓ No NaN values remaining")
    
    # =========================================================================
    # Step 2.12: Feature Scaling
    # =========================================================================
    log_message("Step 2.12: Scaling numerical features...")
    
    # Define feature groups
    numerical_features = [
        'lag_1', 'lag_7', 'lag_14', 'lag_28',
        'rolling_mean_7', 'rolling_mean_28',
        'rolling_std_7', 'rolling_std_28',
        'rolling_max_28', 'rolling_min_28',
        'days_since_last_sale', 'sale_frequency_7d', 'sale_frequency_28d',
        'consecutive_zeros', 'historical_sparsity',
        'sell_price', 'price_change', 'price_relative', 'price_volatility'
    ]
    
    cyclical_features = [
        'dow_sin', 'dow_cos', 'dom_sin', 'dom_cos', 'month_sin', 'month_cos'
    ]
    
    binary_features = [
        'is_weekend', 'is_month_start', 'is_month_end', 'is_holiday',
        'snap_CA', 'snap_TX', 'snap_WI'
    ]
    
    id_features = [
        'id_encoded', 'item_id_encoded', 'dept_id_encoded',
        'cat_id_encoded', 'store_id_encoded', 'state_id_encoded'
    ]
    
    # FIT scaler on training data ONLY
    scaler = StandardScaler()
    scaler.fit(train_df[numerical_features])
    
    # TRANSFORM all sets
    train_df[numerical_features] = scaler.transform(train_df[numerical_features])
    val_df[numerical_features] = scaler.transform(val_df[numerical_features])
    test_df[numerical_features] = scaler.transform(test_df[numerical_features])
    
    # Save scaler
    joblib.dump(scaler, 'models/feature_scaler.pkl')
    log_message(f"  ✓ Features scaled and scaler saved")
    
    # =========================================================================
    # Step 2.13: Save Processed Data
    # =========================================================================
    log_message("Step 2.13: Saving processed data...")
    
    # Save processed dataframes
    train_df.to_parquet('outputs/train_processed.parquet', index=False)
    val_df.to_parquet('outputs/val_processed.parquet', index=False)
    test_df.to_parquet('outputs/test_processed.parquet', index=False)
    
    log_message(f"  Saved outputs/train_processed.parquet")
    log_message(f"  Saved outputs/val_processed.parquet")
    log_message(f"  Saved outputs/test_processed.parquet")
    
    # Save feature metadata
    all_features = numerical_features + cyclical_features + binary_features
    
    feature_metadata = {
        'numerical_features': numerical_features,
        'cyclical_features': cyclical_features,
        'binary_features': binary_features,
        'id_features': id_features,
        'all_features': all_features,
        'target': 'sales',
        'sequence_length': 28,
        'forecast_horizon': 28,
        'train_size': len(train_df),
        'val_size': len(val_df),
        'test_size': len(test_df),
        'n_products': train_df['id_encoded'].nunique(),
        'n_stores': train_df['store_id_encoded'].nunique(),
        'n_categories': train_df['cat_id_encoded'].nunique(),
        'n_depts': train_df['dept_id_encoded'].nunique(),
        'train_date_range': (str(train_df['date'].min()), str(train_df['date'].max())),
        'val_date_range': (str(val_df['date'].min()), str(val_df['date'].max())),
        'test_date_range': (str(test_df['date'].min()), str(test_df['date'].max()))
    }
    
    with open('models/feature_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(feature_metadata, f, indent=2)
    log_message(f"  Saved models/feature_metadata.json")
    
    # Print feature summary
    log_message(f"\n  FEATURE SUMMARY:")
    log_message(f"  ─────────────────────────────────────")
    log_message(f"  Numerical features: {len(numerical_features)}")
    log_message(f"  Cyclical features: {len(cyclical_features)}")
    log_message(f"  Binary features: {len(binary_features)}")
    log_message(f"  ID features: {len(id_features)}")
    log_message(f"  Total features: {len(all_features)}")
    log_message(f"  ─────────────────────────────────────")
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"\nPHASE 2 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return {
        'train_df': train_df,
        'val_df': val_df,
        'test_df': test_df,
        'feature_metadata': feature_metadata
    }

if __name__ == "__main__":
    main()

