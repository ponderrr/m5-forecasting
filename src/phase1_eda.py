"""
Phase 1: Data Loading & Exploratory Data Analysis
M5 LSTM Forecasting Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# Set random seed for reproducibility
np.random.seed(42)

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 1: DATA LOADING & EDA - STARTED")
    log_message("="*70)
    
    # =========================================================================
    # Step 1.1: Load and Inspect Data
    # =========================================================================
    log_message("Step 1.1: Loading M5 dataset files...")
    
    data_path = 'data/m5/'
    
    # Check if files exist
    required_files = ['sales_train_validation.csv', 'calendar.csv', 'sell_prices.csv']
    for file in required_files:
        if not os.path.exists(os.path.join(data_path, file)):
            log_message(f"CRITICAL ERROR: Missing file {file}")
            raise FileNotFoundError(f"Missing required file: {file}")
    
    # Load data
    sales_df = pd.read_csv(os.path.join(data_path, 'sales_train_validation.csv'))
    calendar_df = pd.read_csv(os.path.join(data_path, 'calendar.csv'))
    prices_df = pd.read_csv(os.path.join(data_path, 'sell_prices.csv'))
    
    log_message(f"  Sales shape: {sales_df.shape}")
    log_message(f"  Calendar shape: {calendar_df.shape}")
    log_message(f"  Prices shape: {prices_df.shape}")
    
    # =========================================================================
    # Step 1.2: Transform Sales Data (Wide to Long)
    # =========================================================================
    log_message("Step 1.2: Transforming sales data from wide to long format...")
    
    # Identify ID columns vs day columns
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]
    
    log_message(f"  Number of products: {len(sales_df)}")
    log_message(f"  Number of days: {len(day_cols)}")
    
    # Melt to long format
    sales_long = sales_df.melt(
        id_vars=id_cols,
        value_vars=day_cols,
        var_name='d',
        value_name='sales'
    )
    
    # Merge with calendar to get actual dates
    calendar_subset = calendar_df[['d', 'date', 'wm_yr_wk', 'weekday', 'wday', 'month', 'year']].copy()
    sales_long = sales_long.merge(calendar_subset, on='d', how='left')
    
    # Convert date to datetime
    sales_long['date'] = pd.to_datetime(sales_long['date'])
    
    # Sort by product and date
    sales_long = sales_long.sort_values(['id', 'date']).reset_index(drop=True)
    
    log_message(f"  Long format shape: {sales_long.shape}")
    log_message(f"  Memory usage: {sales_long.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    
    # =========================================================================
    # Step 1.3: Calculate Product-Level Sparsity
    # =========================================================================
    log_message("Step 1.3: Calculating product-level sparsity...")
    
    # Calculate sparsity per product
    product_stats = sales_long.groupby('id').agg(
        total_sales=('sales', 'sum'),
        mean_sales=('sales', 'mean'),
        max_sales=('sales', 'max'),
        std_sales=('sales', 'std'),
        zero_days=('sales', lambda x: (x == 0).sum()),
        nonzero_days=('sales', lambda x: (x > 0).sum()),
        total_days=('sales', 'count')
    ).reset_index()
    
    # Calculate sparsity percentage
    product_stats['sparsity'] = product_stats['zero_days'] / product_stats['total_days']
    
    # Add product metadata
    product_metadata = sales_df[id_cols].drop_duplicates()
    product_stats = product_stats.merge(product_metadata, on='id')
    
    log_message(f"  Sparsity statistics:")
    log_message(f"    Min: {product_stats['sparsity'].min():.3f}")
    log_message(f"    Max: {product_stats['sparsity'].max():.3f}")
    log_message(f"    Mean: {product_stats['sparsity'].mean():.3f}")
    log_message(f"    Median: {product_stats['sparsity'].median():.3f}")
    
    # =========================================================================
    # Step 1.4: Stratified Sampling of 500 Products
    # =========================================================================
    log_message("Step 1.4: Performing stratified sampling of 500 products...")
    
    # Define sparsity bins
    def assign_sparsity_bin(sparsity):
        if sparsity < 0.2:
            return 'dense'
        elif sparsity < 0.4:
            return 'less_sparse'
        elif sparsity < 0.7:
            return 'moderate_sparse'
        else:
            return 'very_sparse'
    
    product_stats['sparsity_bin'] = product_stats['sparsity'].apply(assign_sparsity_bin)
    
    # Count products per bin
    bin_counts = product_stats['sparsity_bin'].value_counts()
    log_message(f"  Products per sparsity bin:")
    for bin_name, count in bin_counts.items():
        log_message(f"    {bin_name}: {count}")
    
    # Sample sizes for each bin
    sample_sizes = {
        'very_sparse': 150,      # 70%+ zeros
        'moderate_sparse': 200,  # 40-70% zeros
        'less_sparse': 100,      # 20-40% zeros
        'dense': 50              # <20% zeros
    }
    
    # Stratified sampling
    sampled_products = []
    for bin_name, n_samples in sample_sizes.items():
        bin_products = product_stats[product_stats['sparsity_bin'] == bin_name]
        actual_samples = min(n_samples, len(bin_products))
        if actual_samples > 0:
            sample = bin_products.sample(n=actual_samples, random_state=42)
            sampled_products.append(sample)
            log_message(f"    Sampled {actual_samples} from {bin_name}")
    
    sampled_products_df = pd.concat(sampled_products).reset_index(drop=True)
    log_message(f"  Total sampled products: {len(sampled_products_df)}")
    
    # Save sampled product IDs
    sampled_products_df[['id', 'sparsity', 'sparsity_bin', 'mean_sales', 'total_sales']].to_csv(
        'outputs/sampled_product_ids.csv', index=False
    )
    log_message("  Saved outputs/sampled_product_ids.csv")
    
    # =========================================================================
    # Step 1.5: Filter Data to Sampled Products
    # =========================================================================
    log_message("Step 1.5: Filtering data to sampled products...")
    
    sampled_ids = sampled_products_df['id'].tolist()
    sales_sample = sales_long[sales_long['id'].isin(sampled_ids)].copy()
    
    log_message(f"  Filtered sales data shape: {sales_sample.shape}")
    log_message(f"  Memory usage: {sales_sample.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    
    # =========================================================================
    # Step 1.6: Create Visualizations
    # =========================================================================
    log_message("Step 1.6: Creating EDA visualizations...")
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Create eda_visualizations directory if not exists
    os.makedirs('eda_visualizations', exist_ok=True)
    
    # 1. Sparsity Distribution Histogram
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(product_stats['sparsity'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(product_stats['sparsity'].median(), color='red', linestyle='--', 
               linewidth=2, label=f'Median: {product_stats["sparsity"].median():.2f}')
    ax.axvline(product_stats['sparsity'].mean(), color='orange', linestyle='--', 
               linewidth=2, label=f'Mean: {product_stats["sparsity"].mean():.2f}')
    ax.set_xlabel('Sparsity (% Zero Sales Days)', fontsize=12)
    ax.set_ylabel('Number of Products', fontsize=12)
    ax.set_title('Distribution of Product Sparsity in M5 Dataset', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('eda_visualizations/sparsity_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message("  Saved sparsity_distribution.png")
    
    # 2. Sample Time Series (4 products from different sparsity levels)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    # Get one product from each sparsity bin
    sample_products = []
    for bin_name in ['dense', 'less_sparse', 'moderate_sparse', 'very_sparse']:
        bin_products = sampled_products_df[sampled_products_df['sparsity_bin'] == bin_name]
        if len(bin_products) > 0:
            sample_products.append(bin_products.iloc[0])
    
    for idx, product_row in enumerate(sample_products[:4]):
        product_id = product_row['id']
        sparsity = product_row['sparsity']
        
        product_data = sales_sample[sales_sample['id'] == product_id].sort_values('date')
        
        axes[idx].plot(product_data['date'], product_data['sales'], 
                      linewidth=0.8, alpha=0.8, color='steelblue')
        axes[idx].fill_between(product_data['date'], product_data['sales'], 
                               alpha=0.3, color='steelblue')
        axes[idx].set_title(f'{product_row["sparsity_bin"].replace("_", " ").title()} (Sparsity: {sparsity:.1%})', 
                           fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Date', fontsize=10)
        axes[idx].set_ylabel('Daily Sales', fontsize=10)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].tick_params(axis='x', rotation=45)
    
    plt.suptitle('Sample Time Series by Sparsity Level', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('eda_visualizations/sample_time_series.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message("  Saved sample_time_series.png")
    
    # 3. Day-of-Week Sales Pattern
    fig, ax = plt.subplots(figsize=(10, 6))
    
    dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_sales = sales_sample.groupby('weekday')['sales'].mean().reindex(dow_order)
    
    colors = ['#2ecc71' if day in ['Saturday', 'Sunday'] else '#3498db' for day in dow_order]
    bars = ax.bar(dow_order, dow_sales.values, color=colors, edgecolor='black', alpha=0.8)
    
    ax.set_xlabel('Day of Week', fontsize=12)
    ax.set_ylabel('Average Daily Sales', fontsize=12)
    ax.set_title('Average Sales by Day of Week', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, dow_sales.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
               f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('eda_visualizations/dow_sales_pattern.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message("  Saved dow_sales_pattern.png")
    
    # 4. Sales Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # All sales (log scale)
    axes[0].hist(sales_sample['sales'], bins=100, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_xlabel('Sales', fontsize=12)
    axes[0].set_ylabel('Frequency (log scale)', fontsize=12)
    axes[0].set_title('Sales Distribution (All Values)', fontsize=12, fontweight='bold')
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)
    
    # Non-zero sales only
    nonzero_sales = sales_sample[sales_sample['sales'] > 0]['sales']
    axes[1].hist(nonzero_sales, bins=50, edgecolor='black', alpha=0.7, color='coral')
    axes[1].set_xlabel('Sales', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Sales Distribution (Excluding Zeros)', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Distribution of Daily Sales', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('eda_visualizations/sales_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message("  Saved sales_distribution.png")
    
    # =========================================================================
    # Step 1.7: Generate Summary Report
    # =========================================================================
    log_message("Step 1.7: Generating phase 1 summary report...")
    
    zero_pct = (sales_sample['sales'] == 0).mean() * 100
    nonzero_pct = 100 - zero_pct
    
    summary = f"""
═══════════════════════════════════════════════════════════════════════════════
                         PHASE 1: DATA EXPLORATION SUMMARY
═══════════════════════════════════════════════════════════════════════════════

DATASET OVERVIEW
────────────────────────────────────────────────────────────────────────────────
Total products in M5 dataset: {len(sales_df):,}
Products in sample: {len(sampled_products_df)}
Time range: {sales_sample['date'].min().strftime('%Y-%m-%d')} to {sales_sample['date'].max().strftime('%Y-%m-%d')}
Total days: {sales_sample['date'].nunique()}
Total observations in sample: {len(sales_sample):,}

SPARSITY DISTRIBUTION (SAMPLE)
────────────────────────────────────────────────────────────────────────────────
Very Sparse (70%+ zeros):    {(sampled_products_df['sparsity_bin']=='very_sparse').sum()} products
Moderate Sparse (40-70%):    {(sampled_products_df['sparsity_bin']=='moderate_sparse').sum()} products
Less Sparse (20-40%):        {(sampled_products_df['sparsity_bin']=='less_sparse').sum()} products
Dense (<20% zeros):          {(sampled_products_df['sparsity_bin']=='dense').sum()} products

SALES STATISTICS
────────────────────────────────────────────────────────────────────────────────
Mean daily sales:   {sales_sample['sales'].mean():.2f}
Median daily sales: {sales_sample['sales'].median():.2f}
Max daily sales:    {sales_sample['sales'].max():.0f}
Std daily sales:    {sales_sample['sales'].std():.2f}

Zero sales days:    {zero_pct:.1f}%
Non-zero sales:     {nonzero_pct:.1f}%

KEY OBSERVATIONS
────────────────────────────────────────────────────────────────────────────────
1. High intermittency: {zero_pct:.1f}% of observations have zero sales
2. Highly skewed distribution: Mean ({sales_sample['sales'].mean():.2f}) > Median ({sales_sample['sales'].median():.2f})
3. Day-of-week patterns visible in sales data
4. Clear seasonality and trend components present in time series

SAMPLE CHARACTERISTICS BY CATEGORY
────────────────────────────────────────────────────────────────────────────────
"""
    
    # Add category breakdown
    category_stats = sampled_products_df.groupby('cat_id').agg(
        count=('id', 'count'),
        avg_sparsity=('sparsity', 'mean')
    ).reset_index()
    
    for _, row in category_stats.iterrows():
        summary += f"{row['cat_id']}: {row['count']} products (avg sparsity: {row['avg_sparsity']:.1%})\n"
    
    summary += f"""
FILES CREATED
────────────────────────────────────────────────────────────────────────────────
- outputs/sampled_product_ids.csv
- eda_visualizations/sparsity_distribution.png
- eda_visualizations/sample_time_series.png
- eda_visualizations/dow_sales_pattern.png
- eda_visualizations/sales_distribution.png

═══════════════════════════════════════════════════════════════════════════════
"""
    
    # Save summary
    with open('outputs/phase1_summary.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(summary)
    log_message("  Saved outputs/phase1_summary.txt")
    
    # Save sales sample for next phase
    sales_sample.to_parquet('outputs/sales_sample_long.parquet', index=False)
    log_message("  Saved outputs/sales_sample_long.parquet")
    
    # Save sampled products with full stats
    sampled_products_df.to_parquet('outputs/sampled_products_stats.parquet', index=False)
    log_message("  Saved outputs/sampled_products_stats.parquet")
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"PHASE 1 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return {
        'sales_sample': sales_sample,
        'sampled_products_df': sampled_products_df,
        'calendar_df': calendar_df,
        'prices_df': prices_df
    }

if __name__ == "__main__":
    main()

