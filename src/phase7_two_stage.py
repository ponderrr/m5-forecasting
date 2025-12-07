"""
Phase 7: Two-Stage Model (Optional)
M5 LSTM Forecasting Project

Implements a two-stage hurdle model:
- Stage 1: Binary classifier (will there be a sale?)
- Stage 2: Magnitude regressor (how much?)
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score
from sklearn.ensemble import GradientBoostingClassifier
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def build_classifier_model(input_dim):
    """Build binary classifier for Stage 1 (will there be a sale?)"""
    inputs = Input(shape=(input_dim,))
    
    x = Dense(128, activation='relu')(inputs)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    
    # Binary output: probability of sale
    output = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def build_magnitude_model(input_dim):
    """Build regressor for Stage 2 (how much will sell?)"""
    inputs = Input(shape=(input_dim,))
    
    x = Dense(128, activation='relu')(inputs)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    
    # Continuous output: magnitude of sale
    output = Dense(1, activation='relu')(x)
    
    model = Model(inputs=inputs, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mae',
        metrics=['mae']
    )
    
    return model

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 7: TWO-STAGE MODEL (OPTIONAL) - STARTED")
    log_message("="*70)
    
    # Check if we should skip this phase
    try:
        with open('outputs/evaluation_results.json', 'r') as f:
            eval_results = json.load(f)
        
        # Check if LSTM beat baseline
        if eval_results['baseline_comparison']['improvement_pct'] <= 0:
            log_message("  ⚠ LSTM did not beat baseline - skipping two-stage model")
            log_message("  NOTE: Two-stage model left as future work")
            log_message("="*70)
            return None
    except Exception as e:
        log_message(f"  Warning: Could not load evaluation results: {e}")
    
    # =========================================================================
    # Step 7.1: Load and Prepare Data
    # =========================================================================
    log_message("Step 7.1: Loading and preparing data for two-stage model...")
    
    # Load sequences - we'll flatten them for the simple two-stage model
    X_train_num = np.load('outputs/X_train_num.npy')
    y_train = np.load('outputs/y_train.npy')
    X_test_num = np.load('outputs/X_test_num.npy')
    y_test = np.load('outputs/y_test.npy')
    
    # Flatten sequences to (samples * horizon, features)
    # Use the last timestep features for each prediction day
    n_train_seq, seq_len, n_features = X_train_num.shape
    n_test_seq = X_test_num.shape[0]
    horizon = y_train.shape[1]
    
    # For simplicity, use last timestep features for all horizon days
    X_train_flat = np.repeat(X_train_num[:, -1, :], horizon, axis=0)
    y_train_flat = y_train.flatten()
    
    X_test_flat = np.repeat(X_test_num[:, -1, :], horizon, axis=0)
    y_test_flat = y_test.flatten()
    
    log_message(f"  Training samples: {len(y_train_flat):,}")
    log_message(f"  Test samples: {len(y_test_flat):,}")
    log_message(f"  Feature dimension: {X_train_flat.shape[1]}")
    
    # Create binary targets
    y_train_binary = (y_train_flat > 0).astype(int)
    y_test_binary = (y_test_flat > 0).astype(int)
    
    log_message(f"  Training positive class ratio: {y_train_binary.mean():.3f}")
    log_message(f"  Test positive class ratio: {y_test_binary.mean():.3f}")
    
    # =========================================================================
    # Step 7.2: Train Stage 1 - Binary Classifier
    # =========================================================================
    log_message("Step 7.2: Training Stage 1 - Binary Classifier...")
    
    classifier = build_classifier_model(X_train_flat.shape[1])
    
    # Sample for faster training (optional)
    sample_size = min(100000, len(X_train_flat))
    sample_idx = np.random.choice(len(X_train_flat), sample_size, replace=False)
    
    X_train_sample = X_train_flat[sample_idx]
    y_train_binary_sample = y_train_binary[sample_idx]
    
    history_classifier = classifier.fit(
        X_train_sample, y_train_binary_sample,
        batch_size=256,
        epochs=20,
        validation_split=0.1,
        verbose=1
    )
    
    # Evaluate classifier
    y_pred_binary = (classifier.predict(X_test_flat) > 0.5).astype(int).flatten()
    classifier_accuracy = accuracy_score(y_test_binary, y_pred_binary)
    classifier_f1 = f1_score(y_test_binary, y_pred_binary)
    
    log_message(f"  Classifier Accuracy: {classifier_accuracy:.4f}")
    log_message(f"  Classifier F1 Score: {classifier_f1:.4f}")
    
    # Save classifier
    classifier.save('models/two_stage_classifier.keras')
    log_message(f"  Saved models/two_stage_classifier.keras")
    
    # =========================================================================
    # Step 7.3: Train Stage 2 - Magnitude Regressor
    # =========================================================================
    log_message("Step 7.3: Training Stage 2 - Magnitude Regressor...")
    
    # Train only on non-zero samples
    nonzero_mask_train = y_train_flat > 0
    X_train_nonzero = X_train_flat[nonzero_mask_train]
    y_train_nonzero = y_train_flat[nonzero_mask_train]
    
    log_message(f"  Non-zero training samples: {len(y_train_nonzero):,}")
    
    regressor = build_magnitude_model(X_train_nonzero.shape[1])
    
    # Sample for faster training
    sample_size = min(100000, len(X_train_nonzero))
    sample_idx = np.random.choice(len(X_train_nonzero), sample_size, replace=False)
    
    history_regressor = regressor.fit(
        X_train_nonzero[sample_idx], y_train_nonzero[sample_idx],
        batch_size=256,
        epochs=20,
        validation_split=0.1,
        verbose=1
    )
    
    # Save regressor
    regressor.save('models/two_stage_regressor.keras')
    log_message(f"  Saved models/two_stage_regressor.keras")
    
    # =========================================================================
    # Step 7.4: Combine Predictions
    # =========================================================================
    log_message("Step 7.4: Combining two-stage predictions...")
    
    # Get probability of sale from classifier
    p_sale = classifier.predict(X_test_flat).flatten()
    
    # Get magnitude predictions from regressor
    magnitude = regressor.predict(X_test_flat).flatten()
    
    # Combined prediction: P(sale) * magnitude
    y_pred_two_stage = p_sale * magnitude
    
    # Also try threshold-based approach
    threshold = 0.5
    y_pred_threshold = np.where(p_sale > threshold, magnitude, 0)
    
    # =========================================================================
    # Step 7.5: Evaluate Two-Stage Model
    # =========================================================================
    log_message("Step 7.5: Evaluating two-stage model...")
    
    mae_two_stage = mean_absolute_error(y_test_flat, y_pred_two_stage)
    rmse_two_stage = np.sqrt(mean_squared_error(y_test_flat, y_pred_two_stage))
    
    mae_threshold = mean_absolute_error(y_test_flat, y_pred_threshold)
    rmse_threshold = np.sqrt(mean_squared_error(y_test_flat, y_pred_threshold))
    
    # Load single-stage LSTM results for comparison
    with open('outputs/evaluation_results.json', 'r') as f:
        lstm_results = json.load(f)
    
    lstm_mae = lstm_results['test_mae']
    lstm_rmse = lstm_results['test_rmse']
    
    log_message(f"\n  TWO-STAGE MODEL RESULTS:")
    log_message(f"  ─────────────────────────────────────")
    log_message(f"  Method                    MAE       RMSE")
    log_message(f"  ─────────────────────────────────────")
    log_message(f"  LSTM (single-stage)       {lstm_mae:.4f}    {lstm_rmse:.4f}")
    log_message(f"  Two-Stage (P*M)           {mae_two_stage:.4f}    {rmse_two_stage:.4f}")
    log_message(f"  Two-Stage (threshold)     {mae_threshold:.4f}    {rmse_threshold:.4f}")
    log_message(f"  ─────────────────────────────────────")
    
    # =========================================================================
    # Step 7.6: Create Comparison Visualization
    # =========================================================================
    log_message("Step 7.6: Creating comparison visualization...")
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    methods = ['LSTM\n(Single-Stage)', 'Two-Stage\n(P × M)', 'Two-Stage\n(Threshold)']
    maes = [lstm_mae, mae_two_stage, mae_threshold]
    
    colors = ['#27ae60', '#3498db', '#9b59b6']
    bars = ax.bar(methods, maes, color=colors, edgecolor='black', alpha=0.8)
    
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_title('Model Comparison: Single-Stage LSTM vs Two-Stage Model', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('outputs/two_stage_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    log_message(f"  Saved outputs/two_stage_comparison.png")
    
    # =========================================================================
    # Step 7.7: Save Results
    # =========================================================================
    log_message("Step 7.7: Saving two-stage model results...")
    
    two_stage_results = {
        'classifier_accuracy': float(classifier_accuracy),
        'classifier_f1': float(classifier_f1),
        'mae_combined': float(mae_two_stage),
        'rmse_combined': float(rmse_two_stage),
        'mae_threshold': float(mae_threshold),
        'rmse_threshold': float(rmse_threshold),
        'lstm_mae': float(lstm_mae),
        'lstm_rmse': float(lstm_rmse),
        'comparison': {
            'lstm_vs_twostage_mae_diff': float(lstm_mae - mae_two_stage),
            'best_method': 'LSTM' if lstm_mae < min(mae_two_stage, mae_threshold) else 'Two-Stage'
        }
    }
    
    with open('outputs/two_stage_results.json', 'w', encoding='utf-8') as f:
        json.dump(two_stage_results, f, indent=2)
    log_message(f"  Saved outputs/two_stage_results.json")
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"\nPHASE 7 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return two_stage_results

if __name__ == "__main__":
    main()

