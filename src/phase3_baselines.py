"""
Phase 3: Baseline Models
M5 LSTM Forecasting Project

Establish benchmarks that the LSTM model must beat
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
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

def naive_last_value(train_df, test_df):
    """
    Baseline 1: Naive Forecast (Last Value)
    Forecast = last observed value from training
    """
    forecasts = []
    actuals = []
    product_ids = []
    
    for product_id in test_df['id'].unique():
        # Get last training value for this product
        train_product = train_df[train_df['id'] == product_id]
        if len(train_product) == 0:
            continue
        
        last_value = train_product['sales'].iloc[-1]
        
        # Get test data for this product
        test_product = test_df[test_df['id'] == product_id]
        
        # Forecast = repeat last value for all test days
        forecast = np.full(len(test_product), last_value)
        
        forecasts.extend(forecast)
        actuals.extend(test_product['sales'].values)
        product_ids.extend([product_id] * len(test_product))
    
    return np.array(forecasts), np.array(actuals), product_ids

def seasonal_naive(train_df, test_df, lag=7):
    """
    Baseline 2: Seasonal Naive
    Forecast = value from same day last week (7 days ago)
    """
    forecasts = []
    actuals = []
    product_ids = []
    
    for product_id in test_df['id'].unique():
        train_product = train_df[train_df['id'] == product_id].sort_values('date')
        test_product = test_df[test_df['id'] == product_id].sort_values('date')
        
        if len(train_product) == 0:
            continue
        
        # Get last 'lag' days from training for seasonal pattern
        if len(train_product) >= lag:
            seasonal_pattern = train_product['sales'].iloc[-lag:].values
        else:
            seasonal_pattern = train_product['sales'].values
        
        # Repeat seasonal pattern for test period
        n_test = len(test_product)
        forecast = np.tile(seasonal_pattern, (n_test // lag) + 1)[:n_test]
        
        forecasts.extend(forecast)
        actuals.extend(test_product['sales'].values)
        product_ids.extend([product_id] * len(test_product))
    
    return np.array(forecasts), np.array(actuals), product_ids

def moving_average(train_df, test_df, window=28):
    """
    Baseline 3: Moving Average
    Forecast = average of last N days from training
    """
    forecasts = []
    actuals = []
    product_ids = []
    
    for product_id in test_df['id'].unique():
        train_product = train_df[train_df['id'] == product_id].sort_values('date')
        test_product = test_df[test_df['id'] == product_id].sort_values('date')
        
        if len(train_product) == 0:
            continue
        
        # Calculate moving average from last 'window' days
        if len(train_product) >= window:
            ma = train_product['sales'].iloc[-window:].mean()
        else:
            ma = train_product['sales'].mean()
        
        # Use this MA for all test forecasts
        forecast = np.full(len(test_product), ma)
        
        forecasts.extend(forecast)
        actuals.extend(test_product['sales'].values)
        product_ids.extend([product_id] * len(test_product))
    
    return np.array(forecasts), np.array(actuals), product_ids

def calculate_metrics(actuals, forecasts):
    """Calculate MAE and RMSE"""
    mae = mean_absolute_error(actuals, forecasts)
    rmse = np.sqrt(mean_squared_error(actuals, forecasts))
    return mae, rmse

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 3: BASELINE MODELS - STARTED")
    log_message("="*70)
    
    # =========================================================================
    # Step 3.1: Load Processed Data
    # =========================================================================
    log_message("Step 3.1: Loading processed data...")
    
    train_df = pd.read_parquet('outputs/train_processed.parquet')
    val_df = pd.read_parquet('outputs/val_processed.parquet')
    test_df = pd.read_parquet('outputs/test_processed.parquet')
    
    # For baselines, we need original scale sales - reload from sales sample
    sales_sample = pd.read_parquet('outputs/sales_sample_long.parquet')
    
    # Get original scale train/val/test
    train_ids = train_df[['id', 'date']].copy()
    val_ids = val_df[['id', 'date']].copy()
    test_ids = test_df[['id', 'date']].copy()
    
    train_orig = train_ids.merge(sales_sample[['id', 'date', 'sales']], on=['id', 'date'])
    val_orig = val_ids.merge(sales_sample[['id', 'date', 'sales']], on=['id', 'date'])
    test_orig = test_ids.merge(sales_sample[['id', 'date', 'sales']], on=['id', 'date'])
    
    log_message(f"  Training (original scale): {len(train_orig):,} rows")
    log_message(f"  Validation (original scale): {len(val_orig):,} rows")  
    log_message(f"  Test (original scale): {len(test_orig):,} rows")
    
    # =========================================================================
    # Step 3.2: Run Baseline 1 - Naive Last Value
    # =========================================================================
    log_message("Step 3.2: Running Baseline 1 - Naive (Last Value)...")
    
    naive_forecasts, naive_actuals, naive_ids = naive_last_value(train_orig, test_orig)
    naive_mae, naive_rmse = calculate_metrics(naive_actuals, naive_forecasts)
    
    log_message(f"  Naive (Last Value):")
    log_message(f"    MAE:  {naive_mae:.4f}")
    log_message(f"    RMSE: {naive_rmse:.4f}")
    
    # =========================================================================
    # Step 3.3: Run Baseline 2 - Seasonal Naive
    # =========================================================================
    log_message("Step 3.3: Running Baseline 2 - Seasonal Naive (7-day lag)...")
    
    seasonal_forecasts, seasonal_actuals, seasonal_ids = seasonal_naive(train_orig, test_orig, lag=7)
    seasonal_mae, seasonal_rmse = calculate_metrics(seasonal_actuals, seasonal_forecasts)
    
    log_message(f"  Seasonal Naive (7-day):")
    log_message(f"    MAE:  {seasonal_mae:.4f}")
    log_message(f"    RMSE: {seasonal_rmse:.4f}")
    
    # =========================================================================
    # Step 3.4: Run Baseline 3 - Moving Average
    # =========================================================================
    log_message("Step 3.4: Running Baseline 3 - Moving Average (28-day)...")
    
    ma_forecasts, ma_actuals, ma_ids = moving_average(train_orig, test_orig, window=28)
    ma_mae, ma_rmse = calculate_metrics(ma_actuals, ma_forecasts)
    
    log_message(f"  Moving Average (28-day):")
    log_message(f"    MAE:  {ma_mae:.4f}")
    log_message(f"    RMSE: {ma_rmse:.4f}")
    
    # =========================================================================
    # Step 3.5: Compile Results
    # =========================================================================
    log_message("Step 3.5: Compiling baseline results...")
    
    baseline_summary = pd.DataFrame({
        'Method': ['Naive (Last Value)', 'Seasonal Naive (7-day)', 'Moving Average (28-day)'],
        'MAE': [naive_mae, seasonal_mae, ma_mae],
        'RMSE': [naive_rmse, seasonal_rmse, ma_rmse]
    })
    
    baseline_summary = baseline_summary.sort_values('MAE').reset_index(drop=True)
    
    # Identify best baseline
    best_baseline_mae = baseline_summary['MAE'].min()
    best_baseline_method = baseline_summary.iloc[0]['Method']
    
    log_message(f"\n  ═══════════════════════════════════════════════════════")
    log_message(f"  BASELINE PERFORMANCE SUMMARY")
    log_message(f"  ═══════════════════════════════════════════════════════")
    for _, row in baseline_summary.iterrows():
        log_message(f"  {row['Method']:30s} MAE: {row['MAE']:.4f}  RMSE: {row['RMSE']:.4f}")
    log_message(f"  ═══════════════════════════════════════════════════════")
    log_message(f"  Best baseline: {best_baseline_method}")
    log_message(f"  Target to beat: MAE < {best_baseline_mae:.4f}")
    log_message(f"  ═══════════════════════════════════════════════════════")
    
    # Save results
    baseline_summary.to_csv('outputs/baseline_results.csv', index=False)
    log_message(f"  Saved outputs/baseline_results.csv")
    
    # =========================================================================
    # Step 3.6: Create Visualizations
    # =========================================================================
    log_message("Step 3.6: Creating baseline visualizations...")
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Baseline Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    # MAE comparison
    bars1 = axes[0].bar(baseline_summary['Method'], baseline_summary['MAE'], 
                        color=colors, edgecolor='black', alpha=0.8)
    axes[0].set_ylabel('MAE', fontsize=12)
    axes[0].set_title('Mean Absolute Error by Baseline Method', fontsize=12, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    # RMSE comparison
    bars2 = axes[1].bar(baseline_summary['Method'], baseline_summary['RMSE'],
                        color=colors, edgecolor='black', alpha=0.8)
    axes[1].set_ylabel('RMSE', fontsize=12)
    axes[1].set_title('Root Mean Squared Error by Baseline Method', fontsize=12, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=25)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('outputs/baseline_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved outputs/baseline_comparison.png")
    
    # 2. Sample Predictions Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    # Get 4 sample products
    sample_products = test_orig['id'].unique()[:4]
    
    for idx, product_id in enumerate(sample_products):
        test_product = test_orig[test_orig['id'] == product_id].sort_values('date')
        
        # Get product indices in forecast arrays
        product_mask = np.array(naive_ids) == product_id
        
        if product_mask.sum() > 0:
            n_points = min(100, product_mask.sum())  # Limit to 100 points for clarity
            
            actual = naive_actuals[product_mask][:n_points]
            naive_pred = naive_forecasts[product_mask][:n_points]
            seasonal_pred = seasonal_forecasts[product_mask][:n_points]
            ma_pred = ma_forecasts[product_mask][:n_points]
            
            x = range(n_points)
            
            axes[idx].plot(x, actual, label='Actual', linewidth=2, alpha=0.8, color='black')
            axes[idx].plot(x, naive_pred, label='Naive', linestyle='--', alpha=0.7)
            axes[idx].plot(x, seasonal_pred, label='Seasonal', linestyle='--', alpha=0.7)
            axes[idx].plot(x, ma_pred, label='Moving Avg', linestyle='--', alpha=0.7)
            
            axes[idx].set_title(f'Product: {product_id[:25]}...', fontsize=10)
            axes[idx].set_xlabel('Days in Test Period', fontsize=9)
            axes[idx].set_ylabel('Sales', fontsize=9)
            axes[idx].legend(fontsize=8, loc='upper right')
            axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Baseline Predictions vs Actual Sales (Sample Products)', 
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('outputs/baseline_sample_predictions.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved outputs/baseline_sample_predictions.png")
    
    # 3. Performance by Sparsity Level
    log_message("  Creating performance by sparsity analysis...")
    
    # Calculate sparsity for each product from test data
    product_sparsity = test_orig.groupby('id')['sales'].apply(
        lambda x: (x == 0).sum() / len(x)
    ).reset_index()
    product_sparsity.columns = ['id', 'sparsity']
    
    def assign_sparsity_bin(sparsity):
        if sparsity < 0.3:
            return 'Dense (<30%)'
        elif sparsity < 0.6:
            return 'Medium (30-60%)'
        elif sparsity < 0.8:
            return 'Sparse (60-80%)'
        else:
            return 'Very Sparse (>80%)'
    
    product_sparsity['sparsity_bin'] = product_sparsity['sparsity'].apply(assign_sparsity_bin)
    
    # Calculate MAE by sparsity bin for each baseline
    sparsity_results = []
    
    for bin_name in ['Dense (<30%)', 'Medium (30-60%)', 'Sparse (60-80%)', 'Very Sparse (>80%)']:
        bin_products = product_sparsity[product_sparsity['sparsity_bin'] == bin_name]['id'].values
        
        if len(bin_products) > 0:
            # Create masks for products in this bin
            naive_mask = np.isin(naive_ids, bin_products)
            
            if naive_mask.sum() > 0:
                mae_naive = mean_absolute_error(naive_actuals[naive_mask], naive_forecasts[naive_mask])
                mae_seasonal = mean_absolute_error(seasonal_actuals[naive_mask], seasonal_forecasts[naive_mask])
                mae_ma = mean_absolute_error(ma_actuals[naive_mask], ma_forecasts[naive_mask])
                
                sparsity_results.append({
                    'Sparsity Level': bin_name,
                    'N Products': len(bin_products),
                    'Naive MAE': mae_naive,
                    'Seasonal MAE': mae_seasonal,
                    'MA MAE': mae_ma
                })
    
    sparsity_df = pd.DataFrame(sparsity_results)
    
    log_message(f"\n  PERFORMANCE BY SPARSITY LEVEL:")
    log_message(f"  ─────────────────────────────────────────────────────────")
    for _, row in sparsity_df.iterrows():
        log_message(f"  {row['Sparsity Level']:20s} ({row['N Products']:3d} products)")
        log_message(f"    Naive: {row['Naive MAE']:.4f}  Seasonal: {row['Seasonal MAE']:.4f}  MA: {row['MA MAE']:.4f}")
    
    # Plot by sparsity
    sparsity_melted = sparsity_df.melt(
        id_vars=['Sparsity Level', 'N Products'],
        value_vars=['Naive MAE', 'Seasonal MAE', 'MA MAE'],
        var_name='Method',
        value_name='MAE'
    )
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(sparsity_df))
    width = 0.25
    
    naive_vals = sparsity_df['Naive MAE'].values
    seasonal_vals = sparsity_df['Seasonal MAE'].values
    ma_vals = sparsity_df['MA MAE'].values
    
    bars1 = ax.bar(x - width, naive_vals, width, label='Naive', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, seasonal_vals, width, label='Seasonal', color='#2ecc71', alpha=0.8)
    bars3 = ax.bar(x + width, ma_vals, width, label='Moving Avg', color='#e74c3c', alpha=0.8)
    
    ax.set_xlabel('Sparsity Level', fontsize=12)
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_title('Baseline Performance by Product Sparsity Level', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(sparsity_df['Sparsity Level'], rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('outputs/baseline_by_sparsity.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved outputs/baseline_by_sparsity.png")
    
    # Save sparsity results
    sparsity_df.to_csv('outputs/baseline_by_sparsity.csv', index=False)
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"\nPHASE 3 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return {
        'baseline_summary': baseline_summary,
        'best_baseline_mae': best_baseline_mae,
        'best_baseline_method': best_baseline_method,
        'sparsity_results': sparsity_df
    }

if __name__ == "__main__":
    main()

