"""
Phase 5: Model Training
M5 LSTM Forecasting Project

Train the LSTM model with early stopping and learning rate scheduling
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt

# Import model building function
from phase4_lstm_model import build_lstm_model

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 5: MODEL TRAINING - STARTED")
    log_message("="*70)
    
    # =========================================================================
    # Step 5.1: Load Data and Model Config
    # =========================================================================
    log_message("Step 5.1: Loading sequences and model configuration...")
    
    # Load sequences
    X_train_num = np.load('outputs/X_train_num.npy')
    y_train = np.load('outputs/y_train.npy')
    X_val_num = np.load('outputs/X_val_num.npy')
    y_val = np.load('outputs/y_val.npy')
    
    # Load ID arrays
    id_cols = ['id_encoded', 'store_id_encoded', 'cat_id_encoded', 'dept_id_encoded']
    X_train_ids = {col: np.load(f'outputs/X_train_{col}.npy') for col in id_cols}
    X_val_ids = {col: np.load(f'outputs/X_val_{col}.npy') for col in id_cols}
    
    # Load model config
    with open('models/model_config.json', 'r') as f:
        model_config = json.load(f)
    
    log_message(f"  Training sequences: {len(y_train):,}")
    log_message(f"  Validation sequences: {len(y_val):,}")
    log_message(f"  Input shape: {X_train_num.shape}")
    
    # =========================================================================
    # Step 5.2: Build Model
    # =========================================================================
    log_message("Step 5.2: Building LSTM model...")
    
    model = build_lstm_model(
        num_features=model_config['num_features'],
        n_products=model_config['n_products'],
        n_stores=model_config['n_stores'],
        n_categories=model_config['n_categories'],
        n_depts=model_config['n_depts'],
        seq_length=model_config['seq_length'],
        horizon=model_config['horizon'],
        lstm_units_1=model_config['lstm_units'][0],
        lstm_units_2=model_config['lstm_units'][1],
        dense_units_1=model_config['dense_units'][0],
        dense_units_2=model_config['dense_units'][1],
        dropout_rate=model_config['dropout_rate'],
        product_emb_dim=model_config['embedding_dims']['product'],
        store_emb_dim=model_config['embedding_dims']['store'],
        cat_emb_dim=model_config['embedding_dims']['category'],
        dept_emb_dim=model_config['embedding_dims']['dept']
    )
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mae',
        metrics=['mae', 'mse']
    )
    
    log_message(f"  Model built with {model.count_params():,} parameters")
    
    # =========================================================================
    # Step 5.3: Set Up Callbacks
    # =========================================================================
    log_message("Step 5.3: Setting up callbacks...")
    
    callbacks = [
        EarlyStopping(
            monitor='val_mae',
            patience=15,
            restore_best_weights=True,
            mode='min',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_mae',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            mode='min',
            verbose=1
        ),
        ModelCheckpoint(
            filepath='models/best_model.keras',
            monitor='val_mae',
            save_best_only=True,
            mode='min',
            verbose=1
        )
    ]
    
    # =========================================================================
    # Step 5.4: Prepare Training Data
    # =========================================================================
    log_message("Step 5.4: Preparing training inputs...")
    
    # Prepare inputs as list for multi-input model
    X_train = [
        X_train_num,
        X_train_ids['id_encoded'],
        X_train_ids['store_id_encoded'],
        X_train_ids['cat_id_encoded'],
        X_train_ids['dept_id_encoded']
    ]
    
    X_val = [
        X_val_num,
        X_val_ids['id_encoded'],
        X_val_ids['store_id_encoded'],
        X_val_ids['cat_id_encoded'],
        X_val_ids['dept_id_encoded']
    ]
    
    # =========================================================================
    # Step 5.5: Train Model
    # =========================================================================
    log_message("Step 5.5: Starting model training...")
    log_message(f"  Batch size: 64")
    log_message(f"  Max epochs: 100")
    log_message(f"  Early stopping patience: 15")
    
    training_start = datetime.now()
    
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=100,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )
    
    training_duration = datetime.now() - training_start
    log_message(f"\n  Training completed in {training_duration}")
    
    # =========================================================================
    # Step 5.6: Save Training History
    # =========================================================================
    log_message("Step 5.6: Saving training history...")
    
    # Convert history to dict (handle potential numpy types)
    history_dict = {}
    for key, values in history.history.items():
        history_dict[key] = [float(v) for v in values]
    
    # Add training metadata
    history_dict['epochs_trained'] = len(history.history['loss'])
    history_dict['training_time_seconds'] = training_duration.total_seconds()
    history_dict['final_train_mae'] = float(history.history['mae'][-1])
    history_dict['final_val_mae'] = float(history.history['val_mae'][-1])
    history_dict['best_val_mae'] = float(min(history.history['val_mae']))
    history_dict['best_epoch'] = int(np.argmin(history.history['val_mae']) + 1)
    
    with open('models/training_history.json', 'w', encoding='utf-8') as f:
        json.dump(history_dict, f, indent=2)
    
    log_message(f"  Saved models/training_history.json")
    log_message(f"\n  TRAINING SUMMARY:")
    log_message(f"  ─────────────────────────────────")
    log_message(f"  Epochs trained: {history_dict['epochs_trained']}")
    log_message(f"  Best epoch: {history_dict['best_epoch']}")
    log_message(f"  Best val MAE: {history_dict['best_val_mae']:.4f}")
    log_message(f"  Final train MAE: {history_dict['final_train_mae']:.4f}")
    log_message(f"  Final val MAE: {history_dict['final_val_mae']:.4f}")
    log_message(f"  Training time: {training_duration}")
    
    # =========================================================================
    # Step 5.7: Plot Training History
    # =========================================================================
    log_message("Step 5.7: Creating training plots...")
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history.history['loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history.history['loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MAE)', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    axes[1].plot(epochs, history.history['mae'], 'b-', label='Training MAE', linewidth=2)
    axes[1].plot(epochs, history.history['val_mae'], 'r-', label='Validation MAE', linewidth=2)
    axes[1].axhline(y=history_dict['best_val_mae'], color='g', linestyle='--', 
                    label=f'Best Val MAE: {history_dict["best_val_mae"]:.4f}')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Training and Validation MAE', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/training_plots.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    log_message(f"  Saved outputs/training_plots.png")
    
    # =========================================================================
    # Step 5.8: Validate Model Performance
    # =========================================================================
    log_message("Step 5.8: Validating model performance...")
    
    # Load baseline results for comparison
    baseline_results = pd.read_csv('outputs/baseline_results.csv')
    best_baseline_mae = baseline_results['MAE'].min()
    
    log_message(f"\n  PERFORMANCE COMPARISON:")
    log_message(f"  ─────────────────────────────────────")
    log_message(f"  Best baseline MAE: {best_baseline_mae:.4f}")
    log_message(f"  LSTM val MAE:      {history_dict['best_val_mae']:.4f}")
    
    if history_dict['best_val_mae'] < best_baseline_mae:
        improvement = ((best_baseline_mae - history_dict['best_val_mae']) / best_baseline_mae) * 100
        log_message(f"  ✓ LSTM beats baseline by {improvement:.1f}%")
    else:
        log_message(f"  ⚠ LSTM did not beat baseline - may need tuning")
    
    # Check for overfitting
    train_val_gap = history_dict['final_train_mae'] - history_dict['final_val_mae']
    gap_pct = abs(train_val_gap) / history_dict['final_train_mae'] * 100
    
    log_message(f"\n  OVERFITTING CHECK:")
    log_message(f"  Train-Val MAE gap: {train_val_gap:.4f} ({gap_pct:.1f}%)")
    if gap_pct < 30:
        log_message(f"  ✓ No significant overfitting detected")
    else:
        log_message(f"  ⚠ Some overfitting detected - consider more regularization")
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"\nPHASE 5 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return {
        'model': model,
        'history': history_dict,
        'best_val_mae': history_dict['best_val_mae']
    }

if __name__ == "__main__":
    main()

