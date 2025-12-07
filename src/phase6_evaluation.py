"""
Phase 6: Evaluation & Visualization
M5 LSTM Forecasting Project

Comprehensive model evaluation on test set
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def calculate_directional_accuracy(y_true, y_pred):
    """Calculate what percentage of predictions got the direction right"""
    if len(y_true.shape) == 1:
        # Flatten arrays
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
    
    # Compare direction of change
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    
    return correct / total if total > 0 else 0

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 6: EVALUATION & VISUALIZATION - STARTED")
    log_message("="*70)
    
    # Create evaluation_plots directory
    os.makedirs('evaluation_plots', exist_ok=True)
    
    # =========================================================================
    # Step 6.1: Load Model and Test Data
    # =========================================================================
    log_message("Step 6.1: Loading model and test data...")
    
    # Load model
    model = tf.keras.models.load_model('models/best_model.keras')
    log_message(f"  Model loaded from models/best_model.keras")
    
    # Load test sequences
    X_test_num = np.load('outputs/X_test_num.npy')
    y_test = np.load('outputs/y_test.npy')
    
    # Load ID arrays
    id_cols = ['id_encoded', 'store_id_encoded', 'cat_id_encoded', 'dept_id_encoded']
    X_test_ids = {col: np.load(f'outputs/X_test_{col}.npy') for col in id_cols}
    
    log_message(f"  Test sequences: {len(y_test):,}")
    
    # Prepare test inputs
    X_test = [
        X_test_num,
        X_test_ids['id_encoded'],
        X_test_ids['store_id_encoded'],
        X_test_ids['cat_id_encoded'],
        X_test_ids['dept_id_encoded']
    ]
    
    # Load training history
    with open('models/training_history.json', 'r') as f:
        training_history = json.load(f)
    
    # =========================================================================
    # Step 6.2: Generate Predictions
    # =========================================================================
    log_message("Step 6.2: Generating predictions on test set...")
    
    y_pred = model.predict(X_test, batch_size=64, verbose=1)
    
    log_message(f"  Predictions shape: {y_pred.shape}")
    
    # =========================================================================
    # Step 6.3: Calculate Overall Metrics
    # =========================================================================
    log_message("Step 6.3: Calculating evaluation metrics...")
    
    # Flatten for overall metrics
    y_test_flat = y_test.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Overall metrics
    test_mae = mean_absolute_error(y_test_flat, y_pred_flat)
    test_rmse = np.sqrt(mean_squared_error(y_test_flat, y_pred_flat))
    test_dir_acc = calculate_directional_accuracy(y_test_flat, y_pred_flat)
    
    log_message(f"\n  OVERALL TEST METRICS:")
    log_message(f"  ─────────────────────────────────")
    log_message(f"  MAE:                 {test_mae:.4f}")
    log_message(f"  RMSE:                {test_rmse:.4f}")
    log_message(f"  Directional Accuracy: {test_dir_acc:.4f}")
    
    # =========================================================================
    # Step 6.4: Metrics by Forecast Horizon
    # =========================================================================
    log_message("Step 6.4: Calculating metrics by forecast horizon...")
    
    horizons = {
        'Days 1-7': (0, 7),
        'Days 8-14': (7, 14),
        'Days 15-21': (14, 21),
        'Days 22-28': (21, 28)
    }
    
    horizon_results = []
    for horizon_name, (start, end) in horizons.items():
        y_t = y_test[:, start:end].flatten()
        y_p = y_pred[:, start:end].flatten()
        
        mae = mean_absolute_error(y_t, y_p)
        rmse = np.sqrt(mean_squared_error(y_t, y_p))
        
        horizon_results.append({
            'Horizon': horizon_name,
            'MAE': mae,
            'RMSE': rmse
        })
        log_message(f"  {horizon_name}: MAE={mae:.4f}, RMSE={rmse:.4f}")
    
    horizon_df = pd.DataFrame(horizon_results)
    
    # =========================================================================
    # Step 6.5: Compare with Baselines
    # =========================================================================
    log_message("Step 6.5: Comparing with baseline models...")
    
    baseline_results = pd.read_csv('outputs/baseline_results.csv')
    
    log_message(f"\n  COMPARISON WITH BASELINES:")
    log_message(f"  ─────────────────────────────────────────────────")
    log_message(f"  {'Method':<30} {'MAE':>10} {'Improvement':>15}")
    log_message(f"  ─────────────────────────────────────────────────")
    
    for _, row in baseline_results.iterrows():
        improvement = ((row['MAE'] - test_mae) / row['MAE']) * 100
        log_message(f"  {row['Method']:<30} {row['MAE']:>10.4f} {improvement:>+14.1f}%")
    
    log_message(f"  {'LSTM (Ours)':<30} {test_mae:>10.4f} {'(baseline)':>15}")
    log_message(f"  ─────────────────────────────────────────────────")
    
    best_baseline_mae = baseline_results['MAE'].min()
    if test_mae < best_baseline_mae:
        overall_improvement = ((best_baseline_mae - test_mae) / best_baseline_mae) * 100
        log_message(f"\n  ✓ LSTM beats best baseline by {overall_improvement:.1f}%")
    else:
        log_message(f"\n  ⚠ LSTM did not beat best baseline")
    
    # =========================================================================
    # Step 6.6: Create Visualizations
    # =========================================================================
    log_message("Step 6.6: Creating evaluation visualizations...")
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Actual vs Predicted Scatter Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Sample for faster plotting
    sample_size = min(10000, len(y_test_flat))
    indices = np.random.choice(len(y_test_flat), sample_size, replace=False)
    
    ax.scatter(y_test_flat[indices], y_pred_flat[indices], alpha=0.3, s=10, c='steelblue')
    
    # Perfect prediction line
    max_val = max(y_test_flat.max(), y_pred_flat.max())
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Sales', fontsize=12)
    ax.set_ylabel('Predicted Sales', fontsize=12)
    ax.set_title(f'Actual vs Predicted Sales (MAE: {test_mae:.4f})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation_plots/actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved evaluation_plots/actual_vs_predicted.png")
    
    # 2. Residual Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    residuals = y_test_flat[indices] - y_pred_flat[indices]
    ax.scatter(y_pred_flat[indices], residuals, alpha=0.3, s=10, c='coral')
    ax.axhline(0, color='black', linestyle='--', linewidth=2)
    
    ax.set_xlabel('Predicted Sales', fontsize=12)
    ax.set_ylabel('Residuals (Actual - Predicted)', fontsize=12)
    ax.set_title('Residual Plot', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation_plots/residual_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved evaluation_plots/residual_plot.png")
    
    # 3. Error Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    
    abs_errors = np.abs(y_test_flat - y_pred_flat)
    ax.hist(abs_errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(np.median(abs_errors), color='red', linestyle='--', 
               linewidth=2, label=f'Median: {np.median(abs_errors):.2f}')
    ax.axvline(np.mean(abs_errors), color='orange', linestyle='--',
               linewidth=2, label=f'Mean: {np.mean(abs_errors):.2f}')
    
    ax.set_xlabel('Absolute Error', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Prediction Errors', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation_plots/error_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved evaluation_plots/error_distribution.png")
    
    # 4. Performance by Forecast Horizon
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = range(len(horizon_df))
    bars = ax.bar(x, horizon_df['MAE'], color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'],
                  edgecolor='black', alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(horizon_df['Horizon'])
    ax.set_xlabel('Forecast Horizon', fontsize=12)
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_title('MAE by Forecast Horizon', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('evaluation_plots/performance_by_horizon.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved evaluation_plots/performance_by_horizon.png")
    
    # 5. Sample Time Series Predictions
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    # Get 8 random sequences to plot
    n_samples = 8
    sample_indices = np.random.choice(len(y_test), n_samples, replace=False)
    
    for idx, seq_idx in enumerate(sample_indices):
        actual = y_test[seq_idx]
        predicted = y_pred[seq_idx]
        
        x = range(1, 29)
        axes[idx].plot(x, actual, 'b-', label='Actual', linewidth=2, marker='o', markersize=3)
        axes[idx].plot(x, predicted, 'r--', label='Predicted', linewidth=2, marker='s', markersize=3)
        
        seq_mae = mean_absolute_error(actual, predicted)
        axes[idx].set_title(f'Sequence {seq_idx} (MAE: {seq_mae:.2f})', fontsize=10)
        axes[idx].set_xlabel('Forecast Day', fontsize=9)
        axes[idx].set_ylabel('Sales', fontsize=9)
        axes[idx].legend(fontsize=8)
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Sample 28-Day Forecasts: Actual vs Predicted', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('evaluation_plots/sample_forecasts.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved evaluation_plots/sample_forecasts.png")
    
    # 6. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    methods = baseline_results['Method'].tolist() + ['LSTM (Ours)']
    maes = baseline_results['MAE'].tolist() + [test_mae]
    
    colors = ['#95a5a6'] * len(baseline_results) + ['#27ae60']
    bars = ax.bar(methods, maes, color=colors, edgecolor='black', alpha=0.8)
    
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_title('Model Comparison: MAE on Test Set', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=25)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('evaluation_plots/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved evaluation_plots/model_comparison.png")
    
    # =========================================================================
    # Step 6.7: Save Evaluation Results
    # =========================================================================
    log_message("Step 6.7: Saving evaluation results...")
    
    # Compile all results
    evaluation_results = {
        'test_mae': float(test_mae),
        'test_rmse': float(test_rmse),
        'directional_accuracy': float(test_dir_acc),
        'train_mae': training_history['final_train_mae'],
        'val_mae': training_history['final_val_mae'],
        'best_val_mae': training_history['best_val_mae'],
        'epochs_trained': training_history['epochs_trained'],
        'training_time_seconds': training_history['training_time_seconds'],
        'horizon_results': horizon_results,
        'baseline_comparison': {
            'best_baseline_mae': float(best_baseline_mae),
            'lstm_mae': float(test_mae),
            'improvement_pct': float(((best_baseline_mae - test_mae) / best_baseline_mae) * 100) if test_mae < best_baseline_mae else 0
        },
        'n_test_sequences': len(y_test),
        'n_test_predictions': len(y_test_flat)
    }
    
    with open('outputs/evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, indent=2)
    log_message(f"  Saved outputs/evaluation_results.json")
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'sequence_idx': np.repeat(range(len(y_test)), 28),
        'horizon_day': np.tile(range(1, 29), len(y_test)),
        'actual': y_test_flat,
        'predicted': y_pred_flat,
        'error': y_test_flat - y_pred_flat,
        'abs_error': np.abs(y_test_flat - y_pred_flat)
    })
    predictions_df.to_csv('outputs/test_predictions.csv', index=False)
    log_message(f"  Saved outputs/test_predictions.csv")
    
    # =========================================================================
    # Step 6.8: Generate Evaluation Report
    # =========================================================================
    log_message("Step 6.8: Generating evaluation report...")
    
    report = f"""
═══════════════════════════════════════════════════════════════════════════════
                    M5 LSTM FORECASTING - EVALUATION REPORT
═══════════════════════════════════════════════════════════════════════════════

MODEL PERFORMANCE SUMMARY
────────────────────────────────────────────────────────────────────────────────
                        Train         Validation      Test
────────────────────────────────────────────────────────────────────────────────
MAE                     {training_history['final_train_mae']:.4f}         {training_history['final_val_mae']:.4f}          {test_mae:.4f}
RMSE                    -             -               {test_rmse:.4f}
Directional Accuracy    -             -               {test_dir_acc:.4f}
────────────────────────────────────────────────────────────────────────────────

BASELINE COMPARISON
────────────────────────────────────────────────────────────────────────────────
Method                          MAE         Improvement vs LSTM
────────────────────────────────────────────────────────────────────────────────
"""
    
    for _, row in baseline_results.iterrows():
        improvement = ((row['MAE'] - test_mae) / row['MAE']) * 100
        report += f"{row['Method']:<30} {row['MAE']:.4f}       {improvement:+.1f}%\n"
    
    report += f"LSTM (Ours)                     {test_mae:.4f}       (baseline)\n"
    report += "────────────────────────────────────────────────────────────────────────────────\n"
    
    report += f"""
PERFORMANCE BY FORECAST HORIZON
────────────────────────────────────────────────────────────────────────────────
Horizon                 MAE         RMSE
────────────────────────────────────────────────────────────────────────────────
"""
    
    for _, row in horizon_df.iterrows():
        report += f"{row['Horizon']:<20} {row['MAE']:.4f}       {row['RMSE']:.4f}\n"
    
    report += f"""────────────────────────────────────────────────────────────────────────────────

TRAINING DETAILS
────────────────────────────────────────────────────────────────────────────────
Epochs Trained:         {training_history['epochs_trained']}
Best Epoch:             {training_history['best_epoch']}
Training Time:          {training_history['training_time_seconds']/60:.1f} minutes
Test Sequences:         {len(y_test):,}
Total Predictions:      {len(y_test_flat):,}

VISUALIZATIONS CREATED
────────────────────────────────────────────────────────────────────────────────
- evaluation_plots/actual_vs_predicted.png
- evaluation_plots/residual_plot.png
- evaluation_plots/error_distribution.png
- evaluation_plots/performance_by_horizon.png
- evaluation_plots/sample_forecasts.png
- evaluation_plots/model_comparison.png

═══════════════════════════════════════════════════════════════════════════════
"""
    
    with open('outputs/evaluation_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(report)
    log_message(f"  Saved outputs/evaluation_report.txt")
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"\nPHASE 6 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return evaluation_results

if __name__ == "__main__":
    main()

