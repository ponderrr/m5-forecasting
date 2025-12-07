# M5 LSTM Forecasting - Results Summary

## Problem Statement

Forecast daily Walmart store sales 28 days ahead using historical sales data, accounting for:
- High intermittency (many zero-sales days)
- Seasonality and trend patterns
- Product-specific behaviors

## Approach

### Data Preparation
1. **Sampling**: Stratified sample of 500 products by sparsity level
2. **Feature Engineering**: 
   - Lag features (1, 7, 14, 28 days)
   - Rolling statistics (mean, std, max, min)
   - Intermittency features (days since last sale, sale frequency)
   - Calendar features (cyclical encoding)
   - Price features (change, relative, volatility)

3. **Data Leakage Prevention**:
   - Chronological split: Train (days 1-1400), Val (1401-1650), Test (1651-1913)
   - Expanding window for rolling features in validation/test
   - Scaler fitted on training data only

### Model Architecture
- **Type**: LSTM with Entity Embeddings
- **Sequence Length**: 28 days input → 28 days output
- **Embeddings**: Product (32d), Store (16d), Category (8d), Department (8d)
- **LSTM Layers**: 128 → 64 units with dropout
- **Dense Layers**: 64 → 32 → 28 (output)
- **Total Parameters**: 188,012

### Training
- **Optimizer**: Adam (lr=0.001 with decay)
- **Loss**: Mean Absolute Error (MAE)
- **Regularization**: Dropout (0.2), Early Stopping (patience=15)
- **Epochs Trained**: 17
- **Training Time**: 57.9 minutes

## Results

### Overall Performance
| Metric | Training | Validation | Test |
|--------|----------|------------|------|
| MAE | 1.1814 | 1.3215 | 1.3760 |
| RMSE | - | - | 3.2555 |
| Dir. Accuracy | - | - | 0.4983 |

### Baseline Comparison
| Method | MAE | vs LSTM |
|--------|-----|---------|
| Moving Average (28-day) | 1.6582 | +17.0% |
| Naive (Last Value) | 1.8759 | +26.6% |
| Seasonal Naive (7-day) | 1.9724 | +30.2% |
| **LSTM (Ours)** | **1.3760** | - |

### Performance by Forecast Horizon
- **Days 1-7**: MAE = 1.3135
- **Days 8-14**: MAE = 1.3410
- **Days 15-21**: MAE = 1.3614
- **Days 22-28**: MAE = 1.4882

## Key Insights

1. **LSTM vs Baselines**: Our LSTM model improves upon the best baseline by 17.0%

2. **Horizon Degradation**: As expected, forecast accuracy decreases for longer horizons

3. **Intermittency Handling**: The model learns to predict near-zero values for sparse products

4. **No Overfitting**: Train-Val gap of ~11.9% indicates good generalization

## Visualizations

### Training Progress
![Training Plot](outputs/training_plots.png)

### Model Comparison
![Model Comparison](evaluation_plots/model_comparison.png)

### Sample Forecasts
![Sample Forecasts](evaluation_plots/sample_forecasts.png)

## Conclusions

1. **LSTM with embeddings effectively captures temporal and product-specific patterns**
2. **Proper time series validation prevents data leakage**
3. **The model generalizes well to unseen time periods**
4. **Performance degrades gracefully over the forecast horizon**

## Recommendations for Improvement

1. Add attention mechanisms for variable-length patterns
2. Incorporate external features (promotions, holidays)
3. Try ensemble methods combining LSTM with gradient boosting
4. Implement uncertainty quantification
