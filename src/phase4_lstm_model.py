"""
Phase 4: LSTM Model Implementation
M5 LSTM Forecasting Project

Build and compile the LSTM architecture with embeddings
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
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Embedding, 
    Concatenate, Reshape, RepeatVector, Flatten
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def create_sequences(df, feature_cols, id_cols, seq_length=28, horizon=28):
    """
    Create sequences for LSTM training
    
    Args:
        df: DataFrame with features and target
        feature_cols: List of feature column names
        id_cols: List of ID columns for embeddings
        seq_length: Number of historical days to use (28)
        horizon: Number of days to predict (28)
    
    Returns:
        X_numerical: (num_sequences, seq_length, num_features)
        X_ids: Dict of ID arrays for embeddings
        y: (num_sequences, horizon)
        metadata: List of dicts with sequence info
    """
    sequences_X = []
    sequences_ids = {col: [] for col in id_cols}
    sequences_y = []
    metadata = []
    
    products = df['id'].unique()
    
    for product_id in products:
        product_data = df[df['id'] == product_id].sort_values('date')
        
        if len(product_data) < seq_length + horizon:
            continue
        
        # Extract features and target
        features = product_data[feature_cols].values
        target = product_data['sales'].values
        
        # Get ID values (constant per product)
        id_values = {col: product_data[col].iloc[0] for col in id_cols}
        
        # Sliding window
        for i in range(len(product_data) - seq_length - horizon + 1):
            # Input sequence: features from [i, i+seq_length)
            X_seq = features[i:i+seq_length]
            
            # Target: sales from [i+seq_length, i+seq_length+horizon)
            y_seq = target[i+seq_length:i+seq_length+horizon]
            
            sequences_X.append(X_seq)
            sequences_y.append(y_seq)
            
            for col in id_cols:
                sequences_ids[col].append(id_values[col])
            
            metadata.append({
                'product_id': product_id,
                'sequence_start_idx': i,
                'forecast_start_idx': i + seq_length
            })
    
    X_numerical = np.array(sequences_X, dtype=np.float32)
    X_ids = {col: np.array(sequences_ids[col], dtype=np.int32) for col in id_cols}
    y = np.array(sequences_y, dtype=np.float32)
    
    return X_numerical, X_ids, y, metadata

def build_lstm_model(num_features, n_products, n_stores, n_categories, n_depts,
                     seq_length=28, horizon=28,
                     lstm_units_1=128, lstm_units_2=64,
                     dense_units_1=64, dense_units_2=32,
                     dropout_rate=0.2,
                     product_emb_dim=32, store_emb_dim=16, 
                     cat_emb_dim=8, dept_emb_dim=8):
    """
    Build LSTM model with embeddings for categorical IDs
    
    Architecture:
    - Numerical features → LSTM layers
    - Categorical IDs → Embedding layers → Concatenated with LSTM output
    - Dense layers → 28-day forecast
    """
    
    # Input for numerical features (sequences)
    numerical_input = Input(shape=(seq_length, num_features), name='numerical_input')
    
    # Inputs for embeddings
    product_input = Input(shape=(1,), name='product_input')
    store_input = Input(shape=(1,), name='store_input')
    cat_input = Input(shape=(1,), name='category_input')
    dept_input = Input(shape=(1,), name='dept_input')
    
    # Embedding layers
    product_emb = Embedding(n_products, product_emb_dim, name='product_embedding')(product_input)
    store_emb = Embedding(n_stores, store_emb_dim, name='store_embedding')(store_input)
    cat_emb = Embedding(n_categories, cat_emb_dim, name='category_embedding')(cat_input)
    dept_emb = Embedding(n_depts, dept_emb_dim, name='dept_embedding')(dept_input)
    
    # Flatten embeddings
    product_emb = Flatten()(product_emb)
    store_emb = Flatten()(store_emb)
    cat_emb = Flatten()(cat_emb)
    dept_emb = Flatten()(dept_emb)
    
    # Combine embeddings
    combined_emb = Concatenate()([product_emb, store_emb, cat_emb, dept_emb])
    
    # Repeat embeddings for each time step
    emb_repeated = RepeatVector(seq_length)(combined_emb)
    
    # Concatenate embeddings with numerical features
    combined_input = Concatenate()([numerical_input, emb_repeated])
    
    # LSTM layers
    x = LSTM(lstm_units_1, return_sequences=True, 
             dropout=dropout_rate, recurrent_dropout=dropout_rate,
             name='lstm_1')(combined_input)
    
    x = LSTM(lstm_units_2, return_sequences=False,
             dropout=dropout_rate, recurrent_dropout=dropout_rate,
             name='lstm_2')(x)
    
    # Dense layers
    x = Dense(dense_units_1, activation='relu', name='dense_1')(x)
    x = Dropout(dropout_rate)(x)
    
    x = Dense(dense_units_2, activation='relu', name='dense_2')(x)
    x = Dropout(dropout_rate / 2)(x)
    
    # Output layer - 28 days forecast
    # Using ReLU to ensure non-negative predictions
    output = Dense(horizon, activation='relu', name='output')(x)
    
    # Build model
    model = Model(
        inputs=[numerical_input, product_input, store_input, cat_input, dept_input],
        outputs=output
    )
    
    return model

def main():
    start_time = datetime.now()
    log_message("="*70)
    log_message("PHASE 4: LSTM MODEL IMPLEMENTATION - STARTED")
    log_message("="*70)
    
    # =========================================================================
    # Step 4.1: Load Data and Metadata
    # =========================================================================
    log_message("Step 4.1: Loading processed data and metadata...")
    
    train_df = pd.read_parquet('outputs/train_processed.parquet')
    val_df = pd.read_parquet('outputs/val_processed.parquet')
    test_df = pd.read_parquet('outputs/test_processed.parquet')
    
    with open('models/feature_metadata.json', 'r') as f:
        feature_metadata = json.load(f)
    
    log_message(f"  Train shape: {train_df.shape}")
    log_message(f"  Val shape: {val_df.shape}")
    log_message(f"  Test shape: {test_df.shape}")
    
    # =========================================================================
    # Step 4.2: Define Features
    # =========================================================================
    log_message("Step 4.2: Defining feature columns...")
    
    # Get feature columns from metadata
    numerical_features = feature_metadata['numerical_features']
    cyclical_features = feature_metadata['cyclical_features']
    binary_features = feature_metadata['binary_features']
    
    # Combine all features for LSTM input
    feature_cols = numerical_features + cyclical_features + binary_features
    
    # ID columns for embeddings
    id_cols = ['id_encoded', 'store_id_encoded', 'cat_id_encoded', 'dept_id_encoded']
    
    log_message(f"  Feature columns: {len(feature_cols)}")
    log_message(f"  ID columns for embeddings: {id_cols}")
    
    # =========================================================================
    # Step 4.3: Create Sequences
    # =========================================================================
    log_message("Step 4.3: Creating sequences for LSTM...")
    
    SEQ_LENGTH = 28
    HORIZON = 28
    
    log_message(f"  Sequence length: {SEQ_LENGTH}")
    log_message(f"  Forecast horizon: {HORIZON}")
    
    # Training sequences
    log_message("  Creating training sequences...")
    X_train_num, X_train_ids, y_train, train_meta = create_sequences(
        train_df, feature_cols, id_cols, SEQ_LENGTH, HORIZON
    )
    log_message(f"    Training: {len(y_train):,} sequences")
    
    # Validation sequences
    log_message("  Creating validation sequences...")
    X_val_num, X_val_ids, y_val, val_meta = create_sequences(
        val_df, feature_cols, id_cols, SEQ_LENGTH, HORIZON
    )
    log_message(f"    Validation: {len(y_val):,} sequences")
    
    # Test sequences
    log_message("  Creating test sequences...")
    X_test_num, X_test_ids, y_test, test_meta = create_sequences(
        test_df, feature_cols, id_cols, SEQ_LENGTH, HORIZON
    )
    log_message(f"    Test: {len(y_test):,} sequences")
    
    log_message(f"\n  Sequence shapes:")
    log_message(f"    X_train_num: {X_train_num.shape}")
    log_message(f"    y_train: {y_train.shape}")
    
    # Save sequences for training
    np.save('outputs/X_train_num.npy', X_train_num)
    np.save('outputs/y_train.npy', y_train)
    np.save('outputs/X_val_num.npy', X_val_num)
    np.save('outputs/y_val.npy', y_val)
    np.save('outputs/X_test_num.npy', X_test_num)
    np.save('outputs/y_test.npy', y_test)
    
    # Save ID arrays
    for col in id_cols:
        np.save(f'outputs/X_train_{col}.npy', X_train_ids[col])
        np.save(f'outputs/X_val_{col}.npy', X_val_ids[col])
        np.save(f'outputs/X_test_{col}.npy', X_test_ids[col])
    
    log_message("  Saved sequence arrays to outputs/")
    
    # =========================================================================
    # Step 4.4: Build Model
    # =========================================================================
    log_message("Step 4.4: Building LSTM model architecture...")
    
    # Get dimensions
    num_features = X_train_num.shape[2]
    n_products = train_df['id_encoded'].nunique()
    n_stores = train_df['store_id_encoded'].nunique()
    n_categories = train_df['cat_id_encoded'].nunique()
    n_depts = train_df['dept_id_encoded'].nunique()
    
    log_message(f"  Number of features: {num_features}")
    log_message(f"  Number of products: {n_products}")
    log_message(f"  Number of stores: {n_stores}")
    log_message(f"  Number of categories: {n_categories}")
    log_message(f"  Number of departments: {n_depts}")
    
    # Build model
    model = build_lstm_model(
        num_features=num_features,
        n_products=n_products,
        n_stores=n_stores,
        n_categories=n_categories,
        n_depts=n_depts,
        seq_length=SEQ_LENGTH,
        horizon=HORIZON,
        lstm_units_1=128,
        lstm_units_2=64,
        dense_units_1=64,
        dense_units_2=32,
        dropout_rate=0.2,
        product_emb_dim=32,
        store_emb_dim=16,
        cat_emb_dim=8,
        dept_emb_dim=8
    )
    
    # =========================================================================
    # Step 4.5: Compile Model
    # =========================================================================
    log_message("Step 4.5: Compiling model...")
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mae',
        metrics=['mae', 'mse']
    )
    
    # Print model summary
    log_message("\n  MODEL SUMMARY:")
    log_message("  " + "─"*60)
    
    # Capture summary
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    
    for line in summary_lines:
        log_message(f"  {line}")
    
    # Save summary to file
    with open('models/model_architecture.txt', 'w', encoding='utf-8') as f:
        f.write("LSTM Model Architecture\n")
        f.write("="*60 + "\n\n")
        for line in summary_lines:
            f.write(line + "\n")
    
    log_message(f"\n  Saved models/model_architecture.txt")
    
    # Count parameters
    total_params = model.count_params()
    log_message(f"\n  Total parameters: {total_params:,}")
    
    # =========================================================================
    # Step 4.6: Set Up Callbacks
    # =========================================================================
    log_message("Step 4.6: Setting up training callbacks...")
    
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
    
    log_message("  Callbacks configured:")
    log_message("    - EarlyStopping (patience=15)")
    log_message("    - ReduceLROnPlateau (factor=0.5, patience=5)")
    log_message("    - ModelCheckpoint (save best model)")
    
    # Save model configuration
    model_config = {
        'seq_length': SEQ_LENGTH,
        'horizon': HORIZON,
        'num_features': num_features,
        'n_products': n_products,
        'n_stores': n_stores,
        'n_categories': n_categories,
        'n_depts': n_depts,
        'lstm_units': [128, 64],
        'dense_units': [64, 32],
        'dropout_rate': 0.2,
        'embedding_dims': {
            'product': 32,
            'store': 16,
            'category': 8,
            'dept': 8
        },
        'optimizer': 'adam',
        'learning_rate': 0.001,
        'loss': 'mae',
        'total_params': total_params,
        'train_sequences': len(y_train),
        'val_sequences': len(y_val),
        'test_sequences': len(y_test),
        'feature_cols': feature_cols,
        'id_cols': id_cols
    }
    
    with open('models/model_config.json', 'w', encoding='utf-8') as f:
        json.dump(model_config, f, indent=2)
    
    log_message(f"  Saved models/model_config.json")
    
    # Calculate duration
    duration = datetime.now() - start_time
    log_message(f"\nPHASE 4 COMPLETED in {duration.total_seconds():.1f} seconds")
    log_message("="*70)
    
    return {
        'model': model,
        'callbacks': callbacks,
        'X_train': [X_train_num, X_train_ids['id_encoded'], X_train_ids['store_id_encoded'],
                    X_train_ids['cat_id_encoded'], X_train_ids['dept_id_encoded']],
        'y_train': y_train,
        'X_val': [X_val_num, X_val_ids['id_encoded'], X_val_ids['store_id_encoded'],
                  X_val_ids['cat_id_encoded'], X_val_ids['dept_id_encoded']],
        'y_val': y_val,
        'X_test': [X_test_num, X_test_ids['id_encoded'], X_test_ids['store_id_encoded'],
                   X_test_ids['cat_id_encoded'], X_test_ids['dept_id_encoded']],
        'y_test': y_test,
        'model_config': model_config
    }

if __name__ == "__main__":
    main()

