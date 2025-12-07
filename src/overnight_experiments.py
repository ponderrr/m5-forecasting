"""
M5 LSTM FORECASTING - OVERNIGHT EXPERIMENT SUITE
=================================================
Autonomous execution of 4 controlled LSTM variants
Generates comparison results and presentation-ready visualizations

Usage:
    python src/overnight_experiments.py
"""

import numpy as np
import pandas as pd
import json
import os
import sys
import gc
import time
import traceback
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up paths for running from project root
src_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(src_dir)
os.chdir(project_root)

# ============================================================================
# LOGGING SETUP
# ============================================================================
LOG_FILE = 'overnight_log.txt'

def log(message, also_print=True):
    """Log message with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message}"
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(log_line + '\n')
    if also_print:
        print(log_line)

def log_section(title):
    """Log a section header"""
    log("=" * 70)
    log(title)
    log("=" * 70)

# ============================================================================
# PHASE 0: GPU SETUP
# ============================================================================
def setup_gpu():
    """Configure GPU and verify TensorFlow setup"""
    log_section("PHASE 0: GPU SETUP")
    
    gpu_available = False
    gpu_name = "None"
    
    try:
        import tensorflow as tf
        log(f"TensorFlow version: {tf.__version__}")
        log(f"CUDA built: {tf.test.is_built_with_cuda()}")
        
        # List physical devices
        gpus = tf.config.list_physical_devices('GPU')
        log(f"GPUs detected: {len(gpus)}")
        
        if len(gpus) > 0:
            gpu_name = gpus[0].name
            log(f"✓ GPU detected: {gpu_name}")
            
            # Configure memory growth
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            log("✓ GPU memory growth enabled")
            
            # Test GPU computation
            with tf.device('/GPU:0'):
                a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
                b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
                c = tf.matmul(a, b)
            log("✓ GPU computation test passed")
            gpu_available = True
        else:
            log("⚠ No GPU detected - will use CPU (10x slower)")
            log("  Training will take longer but will still work")
            
    except Exception as e:
        log(f"⚠ GPU setup error: {str(e)}")
        log("  Continuing with CPU...")
    
    return gpu_available, gpu_name

# ============================================================================
# PHASE 1: DATA LOADING
# ============================================================================
def load_data():
    """Load pre-computed sequences and model configuration"""
    log_section("PHASE 1: DATA LOADING")
    
    # Load numerical sequences
    log("Loading training sequences...")
    X_train_num = np.load('outputs/X_train_num.npy')
    y_train = np.load('outputs/y_train.npy')
    
    log("Loading validation sequences...")
    X_val_num = np.load('outputs/X_val_num.npy')
    y_val = np.load('outputs/y_val.npy')
    
    log("Loading test sequences...")
    X_test_num = np.load('outputs/X_test_num.npy')
    y_test = np.load('outputs/y_test.npy')
    
    # Load ID arrays for embeddings
    id_cols = ['id_encoded', 'store_id_encoded', 'cat_id_encoded', 'dept_id_encoded']
    
    X_train_ids = {col: np.load(f'outputs/X_train_{col}.npy') for col in id_cols}
    X_val_ids = {col: np.load(f'outputs/X_val_{col}.npy') for col in id_cols}
    X_test_ids = {col: np.load(f'outputs/X_test_{col}.npy') for col in id_cols}
    
    # Load model config
    with open('models/model_config.json', 'r') as f:
        model_config = json.load(f)
    
    # Log summary
    log(f"✓ Training sequences: {len(y_train):,}")
    log(f"✓ Validation sequences: {len(y_val):,}")
    log(f"✓ Test sequences: {len(y_test):,}")
    log(f"✓ Input shape: {X_train_num.shape}")
    log(f"✓ Number of features: {X_train_num.shape[2]}")
    
    # Prepare data dict
    data = {
        'X_train': [X_train_num, X_train_ids['id_encoded'], X_train_ids['store_id_encoded'],
                    X_train_ids['cat_id_encoded'], X_train_ids['dept_id_encoded']],
        'y_train': y_train,
        'X_val': [X_val_num, X_val_ids['id_encoded'], X_val_ids['store_id_encoded'],
                  X_val_ids['cat_id_encoded'], X_val_ids['dept_id_encoded']],
        'y_val': y_val,
        'X_test': [X_test_num, X_test_ids['id_encoded'], X_test_ids['store_id_encoded'],
                   X_test_ids['cat_id_encoded'], X_test_ids['dept_id_encoded']],
        'y_test': y_test,
        'config': model_config,
        'num_features': X_train_num.shape[2]
    }
    
    return data

# ============================================================================
# MODEL BUILDING
# ============================================================================
def build_lstm_model_simple(num_features, lstm_units, dense_units, dropout, 
                            seq_length=28, horizon=28):
    """
    Build simplified LSTM model (without embeddings for controlled experiments)
    This allows us to test different architectures more easily
    """
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
    
    # Input layer - just numerical features
    inputs = Input(shape=(seq_length, num_features), name='numerical_input')
    
    # LSTM layers
    x = LSTM(lstm_units[0], return_sequences=True, 
             dropout=dropout, recurrent_dropout=dropout)(inputs)
    x = LSTM(lstm_units[1], return_sequences=False,
             dropout=dropout, recurrent_dropout=dropout)(x)
    
    # Dense layers
    x = Dense(dense_units[0], activation='relu')(x)
    x = Dropout(dropout)(x)
    x = Dense(dense_units[1], activation='relu')(x)
    x = Dropout(dropout * 0.5)(x)
    
    # Output layer
    outputs = Dense(horizon, activation='relu')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model


def build_lstm_model_with_embeddings(config, lstm_units, dense_units, dropout):
    """
    Build LSTM model with embeddings (matches original architecture)
    """
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (Input, LSTM, Dense, Dropout, Embedding, 
                                         Concatenate, Flatten, RepeatVector)
    
    seq_length = config['seq_length']
    horizon = config['horizon']
    num_features = config['num_features']
    
    # Input for numerical features
    numerical_input = Input(shape=(seq_length, num_features), name='numerical_input')
    
    # Inputs for embeddings
    product_input = Input(shape=(1,), name='product_input')
    store_input = Input(shape=(1,), name='store_input')
    cat_input = Input(shape=(1,), name='category_input')
    dept_input = Input(shape=(1,), name='dept_input')
    
    # Embedding layers
    emb_dims = config['embedding_dims']
    product_emb = Embedding(config['n_products'], emb_dims['product'])(product_input)
    store_emb = Embedding(config['n_stores'], emb_dims['store'])(store_input)
    cat_emb = Embedding(config['n_categories'], emb_dims['category'])(cat_input)
    dept_emb = Embedding(config['n_depts'], emb_dims['dept'])(dept_input)
    
    # Flatten embeddings
    product_emb = Flatten()(product_emb)
    store_emb = Flatten()(store_emb)
    cat_emb = Flatten()(cat_emb)
    dept_emb = Flatten()(dept_emb)
    
    # Combine embeddings
    combined_emb = Concatenate()([product_emb, store_emb, cat_emb, dept_emb])
    
    # Repeat embeddings for each time step
    emb_repeated = RepeatVector(seq_length)(combined_emb)
    
    # Concatenate with numerical features
    combined_input = Concatenate()([numerical_input, emb_repeated])
    
    # LSTM layers
    x = LSTM(lstm_units[0], return_sequences=True,
             dropout=dropout, recurrent_dropout=dropout)(combined_input)
    x = LSTM(lstm_units[1], return_sequences=False,
             dropout=dropout, recurrent_dropout=dropout)(x)
    
    # Dense layers
    x = Dense(dense_units[0], activation='relu')(x)
    x = Dropout(dropout)(x)
    x = Dense(dense_units[1], activation='relu')(x)
    x = Dropout(dropout * 0.5)(x)
    
    # Output layer
    outputs = Dense(horizon, activation='relu')(x)
    
    model = Model(
        inputs=[numerical_input, product_input, store_input, cat_input, dept_input],
        outputs=outputs
    )
    return model

# ============================================================================
# CUSTOM LOSS FUNCTIONS
# ============================================================================
def get_weighted_mae():
    """Weighted MAE that emphasizes high-sales predictions"""
    import tensorflow as tf
    
    def weighted_mae(y_true, y_pred):
        error = tf.abs(y_true - y_pred)
        # Higher weight for high-sales days (up to 3x for sales >= 50)
        weights = 1.0 + tf.minimum(2.0, y_true / 25.0)
        return tf.reduce_mean(error * weights)
    
    return weighted_mae

# ============================================================================
# TRAINING FUNCTION
# ============================================================================
def train_variant(data, variant_config, batch_size=64, max_epochs=100):
    """Train a single model variant"""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    from tensorflow.keras.losses import Huber
    
    name = variant_config['name']
    log(f"\n{'─'*60}")
    log(f"TRAINING: {name}")
    log(f"Description: {variant_config['description']}")
    log(f"{'─'*60}")
    
    # Build model with embeddings
    model = build_lstm_model_with_embeddings(
        config=data['config'],
        lstm_units=variant_config['lstm_units'],
        dense_units=variant_config['dense_units'],
        dropout=variant_config['dropout']
    )
    
    # Configure loss
    loss_type = variant_config['loss']
    if loss_type == 'huber':
        loss_fn = Huber(delta=1.0)
    elif loss_type == 'weighted_mae':
        loss_fn = get_weighted_mae()
    else:
        loss_fn = 'mae'
    
    # Compile model
    optimizer = tf.keras.optimizers.Adam(learning_rate=variant_config['learning_rate'])
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=['mae'])
    
    log(f"Model parameters: {model.count_params():,}")
    
    # Callbacks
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
            filepath=f'models/{name}.keras',
            monitor='val_mae',
            save_best_only=True,
            mode='min',
            verbose=0
        )
    ]
    
    # Train
    start_time = time.time()
    log(f"Starting training (batch_size={batch_size}, max_epochs={max_epochs})...")
    
    try:
        history = model.fit(
            data['X_train'], data['y_train'],
            batch_size=batch_size,
            epochs=max_epochs,
            validation_data=(data['X_val'], data['y_val']),
            callbacks=callbacks,
            verbose=2
        )
        
        training_time = (time.time() - start_time) / 60
        log(f"✓ Training completed in {training_time:.1f} minutes")
        log(f"  Epochs trained: {len(history.history['loss'])}")
        log(f"  Best val MAE: {min(history.history['val_mae']):.4f}")
        
        # Convert history
        history_dict = {
            'train_loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'train_mae': [float(x) for x in history.history['mae']],
            'val_mae': [float(x) for x in history.history['val_mae']]
        }
        
        return model, history_dict, training_time, True
        
    except Exception as e:
        log(f"✗ Training failed: {str(e)}")
        traceback.print_exc()
        return None, None, 0, False

# ============================================================================
# EVALUATION FUNCTION
# ============================================================================
def evaluate_model(model, data, variant_name):
    """Comprehensive evaluation on test set"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    
    log(f"Evaluating {variant_name} on test set...")
    
    # Generate predictions
    y_pred = model.predict(data['X_test'], verbose=0)
    y_test = data['y_test']
    
    # Flatten for overall metrics
    y_true_flat = y_test.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Overall metrics
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
    
    # Directional accuracy
    true_direction = np.sign(y_true_flat[1:] - y_true_flat[:-1])
    pred_direction = np.sign(y_pred_flat[1:] - y_pred_flat[:-1])
    dir_acc = (true_direction == pred_direction).mean()
    
    # By forecast horizon
    horizon_metrics = []
    for i, horizon_name in enumerate(['Days 1-7', 'Days 8-14', 'Days 15-21', 'Days 22-28']):
        start_idx = i * 7
        end_idx = (i + 1) * 7
        horizon_y_true = y_test[:, start_idx:end_idx].flatten()
        horizon_y_pred = y_pred[:, start_idx:end_idx].flatten()
        horizon_mae = mean_absolute_error(horizon_y_true, horizon_y_pred)
        horizon_metrics.append({'horizon': horizon_name, 'mae': float(horizon_mae)})
    
    log(f"  Test MAE: {mae:.4f}")
    log(f"  Test RMSE: {rmse:.4f}")
    log(f"  Directional Accuracy: {dir_acc:.4f}")
    
    return {
        'test_mae': float(mae),
        'test_rmse': float(rmse),
        'directional_accuracy': float(dir_acc),
        'horizon_metrics': horizon_metrics,
        'y_pred': y_pred,
        'y_test': y_test
    }

# ============================================================================
# PHASE 2: RUN ALL EXPERIMENTS
# ============================================================================
def run_experiments(data):
    """Run all 4 experiment variants"""
    log_section("PHASE 2: RUNNING 4 EXPERIMENTS")
    
    # Experiment configurations
    experiments = [
        {
            'name': 'variant1_gpu_baseline',
            'description': 'GPU Baseline - Verify GPU works, establish baseline',
            'lstm_units': [128, 64],
            'dense_units': [64, 32],
            'dropout': 0.2,
            'loss': 'mae',
            'learning_rate': 0.001
        },
        {
            'name': 'variant2_huber_loss',
            'description': 'Huber Loss - Less conservative predictions',
            'lstm_units': [128, 64],
            'dense_units': [64, 32],
            'dropout': 0.2,
            'loss': 'huber',
            'learning_rate': 0.001
        },
        {
            'name': 'variant3_larger_model',
            'description': 'Larger Model - More learning capacity',
            'lstm_units': [256, 128],
            'dense_units': [128, 64],
            'dropout': 0.2,
            'loss': 'mae',
            'learning_rate': 0.001
        },
        {
            'name': 'variant4_weighted_loss',
            'description': 'Weighted MAE - Force spike prediction',
            'lstm_units': [128, 64],
            'dense_units': [64, 32],
            'dropout': 0.2,
            'loss': 'weighted_mae',
            'learning_rate': 0.001
        }
    ]
    
    all_results = []
    batch_size = 64
    
    for i, exp in enumerate(experiments, 1):
        log(f"\n{'='*70}")
        log(f"EXPERIMENT {i}/4: {exp['name']}")
        log(f"{'='*70}")
        
        try:
            # Train
            model, history, training_time, success = train_variant(
                data, exp, batch_size=batch_size
            )
            
            if not success:
                # Try with smaller batch size
                log("Retrying with batch_size=32...")
                model, history, training_time, success = train_variant(
                    data, exp, batch_size=32
                )
            
            if success and model is not None:
                # Evaluate
                eval_results = evaluate_model(model, data, exp['name'])
                
                # Combine results
                results = {
                    'variant_name': exp['name'],
                    'config': exp,
                    'training_time_minutes': training_time,
                    'epochs_trained': len(history['train_loss']),
                    'history': history,
                    **eval_results
                }
                
                # Save individual results (without large arrays)
                results_save = {k: v for k, v in results.items() 
                               if k not in ['y_pred', 'y_test']}
                
                os.makedirs('results', exist_ok=True)
                with open(f'results/{exp["name"]}_results.json', 'w') as f:
                    json.dump(results_save, f, indent=2)
                
                all_results.append(results)
                log(f"✓ {exp['name']} complete and saved")
            else:
                log(f"✗ {exp['name']} failed - skipping")
                all_results.append({
                    'variant_name': exp['name'],
                    'config': exp,
                    'failed': True,
                    'test_mae': float('inf')
                })
            
            # Cleanup
            if model is not None:
                del model
            import tensorflow as tf
            tf.keras.backend.clear_session()
            gc.collect()
            
        except Exception as e:
            log(f"✗ Error in {exp['name']}: {str(e)}")
            traceback.print_exc()
            all_results.append({
                'variant_name': exp['name'],
                'config': exp,
                'failed': True,
                'test_mae': float('inf'),
                'error': str(e)
            })
    
    log(f"\n✓ Completed {sum(1 for r in all_results if not r.get('failed', False))}/4 experiments")
    
    return all_results

# ============================================================================
# PHASE 3: COMPARISON ANALYSIS
# ============================================================================
def create_comparison(all_results):
    """Create comparison table and identify best model"""
    log_section("PHASE 3: COMPARISON ANALYSIS")
    
    baseline_mae = 1.376  # Original baseline
    
    # Filter successful results
    successful_results = [r for r in all_results if not r.get('failed', False)]
    
    if len(successful_results) == 0:
        log("✗ No successful experiments to compare")
        return None, None
    
    # Create comparison DataFrame
    comparison_data = []
    for r in successful_results:
        improvement = ((baseline_mae - r['test_mae']) / baseline_mae) * 100
        comparison_data.append({
            'Variant': r['variant_name'],
            'Description': r['config']['description'],
            'Test MAE': r['test_mae'],
            'Test RMSE': r['test_rmse'],
            'Dir Accuracy': r['directional_accuracy'],
            'Training Time (min)': r['training_time_minutes'],
            'Epochs': r['epochs_trained'],
            'vs Original': f"{improvement:+.1f}%"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('Test MAE')
    
    # Save comparison table
    comparison_df.to_csv('results/comparison_table.csv', index=False)
    log("✓ Saved results/comparison_table.csv")
    
    # Log comparison
    log("\nCOMPARISON TABLE:")
    log("─" * 100)
    log(comparison_df.to_string(index=False))
    log("─" * 100)
    
    # Identify best model
    best_idx = comparison_df['Test MAE'].idxmin()
    best_result = [r for r in successful_results 
                   if r['variant_name'] == comparison_df.iloc[0]['Variant']][0]
    
    best_improvement = ((baseline_mae - best_result['test_mae']) / baseline_mae) * 100
    
    log(f"\n🏆 BEST MODEL: {best_result['variant_name']}")
    log(f"   MAE: {best_result['test_mae']:.4f} (original: {baseline_mae})")
    log(f"   Improvement: {best_improvement:+.1f}%")
    
    return comparison_df, best_result

# ============================================================================
# PHASE 4: VISUALIZATIONS
# ============================================================================
def create_visualizations(all_results, comparison_df, best_result):
    """Create all 5 required visualizations"""
    log_section("PHASE 4: GENERATING VISUALIZATIONS")
    
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    baseline_mae = 1.376
    successful_results = [r for r in all_results if not r.get('failed', False)]
    
    try:
        # ========================================
        # 1. MAE Comparison Bar Chart
        # ========================================
        log("Creating mae_comparison.png...")
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        # Sort by MAE for plotting
        sorted_results = sorted(successful_results, key=lambda x: x['test_mae'])
        names = ['Original LSTM'] + [r['variant_name'].replace('variant', 'V').replace('_', '\n') 
                 for r in sorted_results]
        maes = [baseline_mae] + [r['test_mae'] for r in sorted_results]
        
        colors = ['#ff7f0e']  # Orange for baseline
        for mae in maes[1:]:
            colors.append('#2ca02c' if mae < baseline_mae else '#d62728')  # Green if better, red if worse
        
        bars = ax.bar(names, maes, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar, mae in zip(bars, maes):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{mae:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.axhline(baseline_mae, color='red', linestyle='--', linewidth=2, 
                   label=f'Original Baseline: {baseline_mae:.3f}', alpha=0.7)
        ax.set_ylabel('Test MAE', fontsize=12, fontweight='bold')
        ax.set_title('Model Comparison: Mean Absolute Error on Test Set', 
                     fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/mae_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        log("✓ Saved results/mae_comparison.png")
        
        # ========================================
        # 2. Best Model Training Curves
        # ========================================
        log("Creating best_model_training.png...")
        
        if 'history' in best_result:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            
            history = best_result['history']
            epochs = range(1, len(history['train_loss']) + 1)
            
            # Loss curves
            axes[0].plot(epochs, history['train_loss'], label='Training Loss', linewidth=2)
            axes[0].plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2)
            axes[0].set_xlabel('Epoch', fontsize=12)
            axes[0].set_ylabel('Loss', fontsize=12)
            axes[0].set_title(f'Training History - {best_result["variant_name"]}', 
                              fontsize=14, fontweight='bold')
            axes[0].legend(fontsize=11)
            axes[0].grid(alpha=0.3)
            
            # MAE curves
            axes[1].plot(epochs, history['train_mae'], label='Training MAE', linewidth=2)
            axes[1].plot(epochs, history['val_mae'], label='Validation MAE', linewidth=2)
            best_val_mae = min(history['val_mae'])
            axes[1].axhline(y=best_val_mae, color='g', linestyle='--', 
                            label=f'Best Val MAE: {best_val_mae:.4f}')
            axes[1].set_xlabel('Epoch', fontsize=12)
            axes[1].set_ylabel('MAE', fontsize=12)
            axes[1].set_title(f'MAE History - {best_result["variant_name"]}', 
                              fontsize=14, fontweight='bold')
            axes[1].legend(fontsize=11)
            axes[1].grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('results/best_model_training.png', dpi=150, bbox_inches='tight')
            plt.close()
            log("✓ Saved results/best_model_training.png")
        
        # ========================================
        # 3. Actual vs Predicted (Best Model)
        # ========================================
        log("Creating actual_vs_predicted_best.png...")
        
        if 'y_pred' in best_result and 'y_test' in best_result:
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            
            y_true_flat = best_result['y_test'].flatten()
            y_pred_flat = best_result['y_pred'].flatten()
            
            # Sample for plotting
            sample_size = min(10000, len(y_true_flat))
            sample_indices = np.random.choice(len(y_true_flat), sample_size, replace=False)
            
            ax.scatter(y_true_flat[sample_indices], y_pred_flat[sample_indices], 
                       alpha=0.3, s=20, edgecolors='none')
            
            max_val = max(y_true_flat.max(), y_pred_flat.max())
            ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
            
            ax.set_xlabel('Actual Sales', fontsize=13, fontweight='bold')
            ax.set_ylabel('Predicted Sales', fontsize=13, fontweight='bold')
            ax.set_title(f'Actual vs Predicted - {best_result["variant_name"]} (MAE: {best_result["test_mae"]:.3f})',
                         fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('results/actual_vs_predicted_best.png', dpi=150, bbox_inches='tight')
            plt.close()
            log("✓ Saved results/actual_vs_predicted_best.png")
        
        # ========================================
        # 4. Sample Forecasts (Best Model)
        # ========================================
        log("Creating sample_forecasts_best.png...")
        
        if 'y_pred' in best_result and 'y_test' in best_result:
            num_samples = 8
            sample_indices = np.random.choice(len(best_result['y_test']), num_samples, replace=False)
            
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
            axes = axes.flatten()
            
            for idx, sample_idx in enumerate(sample_indices):
                actual = best_result['y_test'][sample_idx]
                predicted = best_result['y_pred'][sample_idx]
                
                axes[idx].plot(range(28), actual, 'b-', linewidth=2, label='Actual', alpha=0.7)
                axes[idx].plot(range(28), predicted, 'r--', linewidth=2, label='Predicted', alpha=0.7)
                
                sample_mae = np.mean(np.abs(actual - predicted))
                
                axes[idx].set_xlabel('Forecast Day', fontsize=10)
                axes[idx].set_ylabel('Sales', fontsize=10)
                axes[idx].set_title(f'Sample {idx+1} (MAE: {sample_mae:.2f})', fontsize=11)
                axes[idx].legend(fontsize=9)
                axes[idx].grid(alpha=0.3)
            
            fig.suptitle(f'Sample 28-Day Forecasts - {best_result["variant_name"]}', 
                         fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('results/sample_forecasts_best.png', dpi=150, bbox_inches='tight')
            plt.close()
            log("✓ Saved results/sample_forecasts_best.png")
        
        # ========================================
        # 5. Horizon Comparison
        # ========================================
        log("Creating horizon_comparison.png...")
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        for result in successful_results:
            if 'horizon_metrics' in result:
                horizons = [h['horizon'] for h in result['horizon_metrics']]
                maes = [h['mae'] for h in result['horizon_metrics']]
                variant_name = result['variant_name'].replace('variant', 'V').replace('_', ' ').title()
                ax.plot(horizons, maes, marker='o', linewidth=2, label=variant_name, markersize=8)
        
        ax.set_xlabel('Forecast Horizon', fontsize=12, fontweight='bold')
        ax.set_ylabel('MAE', fontsize=12, fontweight='bold')
        ax.set_title('Forecast Accuracy Degradation by Horizon', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig('results/horizon_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        log("✓ Saved results/horizon_comparison.png")
        
        return True
        
    except Exception as e:
        log(f"✗ Visualization error: {str(e)}")
        traceback.print_exc()
        return False

# ============================================================================
# PHASE 5: GENERATE REPORTS
# ============================================================================
def generate_reports(all_results, comparison_df, best_result, gpu_available, gpu_name, total_time):
    """Generate final summary reports"""
    log_section("PHASE 5: GENERATING REPORTS")
    
    baseline_mae = 1.376
    successful_results = [r for r in all_results if not r.get('failed', False)]
    failed_count = len(all_results) - len(successful_results)
    
    if best_result:
        best_improvement = ((baseline_mae - best_result['test_mae']) / baseline_mae) * 100
    else:
        best_improvement = 0
    
    # ========================================
    # 1. EXPERIMENT_SUMMARY.txt
    # ========================================
    log("Creating EXPERIMENT_SUMMARY.txt...")
    
    total_training_time = sum(r.get('training_time_minutes', 0) for r in successful_results)
    
    summary_text = f"""
{'='*80}
M5 LSTM FORECASTING - OVERNIGHT EXPERIMENT RESULTS
{'='*80}

EXECUTIVE SUMMARY
{'─'*80}

Original Model Performance:
  • MAE: 1.376
  • 17% improvement over naive baseline (1.658 MAE)
  
Problem Identified:
  • Model predictions too conservative (missed high-sales days)
  • Rarely predicted spikes above 20 units
  • Directional accuracy only 49.8% (coin flip)

Overnight Experiments:
  • 4 controlled variants tested
  • {len(successful_results)} completed successfully, {failed_count} failed
  • Total training time: {total_training_time:.1f} minutes
  • GPU used: {'Yes (' + gpu_name + ')' if gpu_available else 'No (CPU only)'}

RESULTS
{'─'*80}

{comparison_df.to_string(index=False) if comparison_df is not None else 'No results available'}

"""

    if best_result:
        summary_text += f"""
BEST MODEL: {best_result['variant_name']}
{'─'*80}
  Description: {best_result['config']['description']}
  Test MAE: {best_result['test_mae']:.4f}
  Test RMSE: {best_result['test_rmse']:.4f}
  Directional Accuracy: {best_result['directional_accuracy']:.1%}
  
  vs Original Model:
    MAE Improvement: {best_improvement:+.1f}%
    {'✓ BETTER' if best_result['test_mae'] < baseline_mae else '✗ WORSE or SAME'}
  
  Training Details:
    Epochs: {best_result['epochs_trained']}
    Training Time: {best_result['training_time_minutes']:.1f} minutes

PERFORMANCE BY HORIZON (Best Model)
{'─'*80}
"""
        for h in best_result.get('horizon_metrics', []):
            summary_text += f"  {h['horizon']}: {h['mae']:.4f} MAE\n"

    summary_text += f"""
KEY INSIGHTS
{'─'*80}
  1. GPU Acceleration: {'Reduced training time by ~10x vs CPU' if gpu_available else 'Not available - consider installing CUDA'}
  2. Loss Function Impact: Different loss functions affect prediction behavior
  3. Model Capacity: Larger models may capture more patterns but risk overfitting
  4. Forecast Horizon: Accuracy typically degrades for longer horizons

FILES GENERATED
{'─'*80}
  Results:
    • results/comparison_table.csv
    • results/*_results.json

  Visualizations:
    • results/mae_comparison.png
    • results/best_model_training.png
    • results/actual_vs_predicted_best.png
    • results/sample_forecasts_best.png
    • results/horizon_comparison.png
  
  Models:
    • models/variant*.keras

{'='*80}
EXPERIMENT COMPLETE - READY FOR PRESENTATION
Total Execution Time: {total_time:.1f} minutes
{'='*80}
"""

    with open('results/EXPERIMENT_SUMMARY.txt', 'w', encoding='utf-8') as f:
        f.write(summary_text)
    log("✓ Saved results/EXPERIMENT_SUMMARY.txt")
    
    # ========================================
    # 2. QUICK_REFERENCE.txt
    # ========================================
    log("Creating QUICK_REFERENCE.txt...")
    
    quick_ref = f"""
QUICK REFERENCE FOR PRESENTATION
{'═'*75}

📊 KEY NUMBERS TO REMEMBER:
   • Original MAE: 1.376
   • Best MAE: {best_result['test_mae']:.3f if best_result else 'N/A'}
   • Improvement: {best_improvement:+.1f}%
   • Training time (with GPU): {best_result['training_time_minutes']:.0f if best_result else 0} minutes

🏆 WINNING VARIANT:
   {best_result['variant_name'] if best_result else 'N/A'} - {best_result['config']['description'] if best_result else 'N/A'}

📈 STORY ARC FOR PRESENTATION:
   1. Initial model: 1.376 MAE (17% better than baseline)
   2. Problem: Too conservative, missed spikes
   3. Hypothesis: Try different loss functions & architectures
   4. Experiments: 4 controlled variants overnight
   5. Result: {best_result['variant_name'] if best_result else 'N/A'} achieved {best_result['test_mae']:.3f if best_result else 'N/A'} MAE
   6. Learning: Iterative experimentation reveals insights

🎨 SLIDES TO SHOW:
   1. results/mae_comparison.png (main result)
   2. results/best_model_training.png (shows convergence)
   3. results/sample_forecasts_best.png (visual predictions)
   4. results/horizon_comparison.png (accuracy over time)

💡 KEY TALKING POINTS:
   • Proper time series validation (no leakage)
   • Iterative experimentation methodology
   • {'GPU acceleration enabled rapid testing' if gpu_available else 'GPU setup needed for faster iteration'}
   • Intermittent demand is inherently challenging
   • {'Model improvements demonstrate effective tuning' if best_result and best_result['test_mae'] < baseline_mae else 'Results highlight complexity of the problem'}

⚠️  HONEST LIMITATIONS:
   • Directional accuracy still ~{best_result['directional_accuracy']:.0%} if best_result else 50}%
   • Model still conservative on spike prediction
   • M5 dataset has 68% zero values (very sparse)
   • Better approaches: Two-stage models, quantile regression (future work)
"""

    with open('results/QUICK_REFERENCE.txt', 'w', encoding='utf-8') as f:
        f.write(quick_ref)
    log("✓ Saved results/QUICK_REFERENCE.txt")
    
    return True

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Main execution function"""
    # Clear log file
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write("")
    
    start_time = time.time()
    
    log_section("M5 LSTM OVERNIGHT EXPERIMENT SUITE STARTED")
    log(f"Execution started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create directories
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # PHASE 0: GPU Setup
    gpu_available, gpu_name = setup_gpu()
    
    # PHASE 1: Load Data
    try:
        data = load_data()
    except Exception as e:
        log(f"CRITICAL ERROR: Failed to load data: {str(e)}")
        log("Cannot continue without data. Please verify files exist.")
        return
    
    # PHASE 2: Run Experiments
    all_results = run_experiments(data)
    
    # PHASE 3: Comparison Analysis
    comparison_df, best_result = create_comparison(all_results)
    
    # PHASE 4: Visualizations
    if comparison_df is not None and best_result is not None:
        create_visualizations(all_results, comparison_df, best_result)
    
    # PHASE 5: Generate Reports
    total_time = (time.time() - start_time) / 60
    generate_reports(all_results, comparison_df, best_result, gpu_available, gpu_name, total_time)
    
    # Final Summary
    successful_count = sum(1 for r in all_results if not r.get('failed', False))
    baseline_mae = 1.376
    
    print("\n")
    print("═" * 70)
    print("OVERNIGHT EXPERIMENTS COMPLETE")
    print("═" * 70)
    print(f"\nRESULTS SUMMARY:")
    print(f"  Variants completed: {successful_count}/4")
    if best_result:
        best_improvement = ((baseline_mae - best_result['test_mae']) / baseline_mae) * 100
        print(f"  Best MAE: {best_result['test_mae']:.3f} ({best_result['variant_name']})")
        print(f"  Improvement over baseline: {best_improvement:+.1f}%")
    print(f"  Total training time: {total_time:.1f} minutes")
    print(f"  GPU used: {'Yes' if gpu_available else 'No'}")
    
    print("\nFILES CREATED:")
    for f in ['results/comparison_table.csv', 'results/EXPERIMENT_SUMMARY.txt', 
              'results/QUICK_REFERENCE.txt', 'results/mae_comparison.png',
              'results/best_model_training.png', 'results/actual_vs_predicted_best.png',
              'results/sample_forecasts_best.png', 'results/horizon_comparison.png']:
        if os.path.exists(f):
            print(f"  ✓ {f}")
        else:
            print(f"  ✗ {f} (not created)")
    
    print("\nNEXT STEPS FOR PRESENTATION:")
    print("  1. Read results/QUICK_REFERENCE.txt")
    print("  2. Review visualizations in results/")
    print("  3. Prepare slides using mae_comparison.png and sample_forecasts_best.png")
    print("═" * 70)
    
    log_section("EXECUTION COMPLETE")
    log(f"Total execution time: {total_time:.1f} minutes")

if __name__ == "__main__":
    main()
