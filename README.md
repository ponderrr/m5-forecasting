<div align="center">

# M5 Demand Forecasting Engine

**Production-grade LSTM neural network for high-accuracy retail demand forecasting with proper temporal validation**

[![Python](https://img.shields.io/badge/Python-3.10+-FF006E?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-8B5CF6?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![CUDA](https://img.shields.io/badge/CUDA-GPU%20Accelerated-00D9FF?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-FF006E?style=for-the-badge)](LICENSE)

<br/>

[Features](#features) • [Architecture](#architecture) • [Results](#results) • [Quick Start](#quick-start) • [Documentation](#documentation)

<br/>

<img src="results/mae_comparison.png" alt="Model Performance Comparison" width="700"/>

</div>

---

## About

M5 Demand Forecasting Engine is a deep learning system built for **multi-horizon retail sales prediction**. It processes historical point-of-sale data and generates accurate 28-day demand forecasts while handling the inherent challenges of intermittent demand patterns.

**The Problem**: Retail demand data is notoriously difficult to forecast — 68% zero-sales days, erratic spike patterns, and strong seasonality create a prediction landscape where traditional methods fail.

**The Solution**: A hybrid LSTM architecture with learned entity embeddings that captures both temporal dynamics and product-specific behaviors, achieving **17-30% improvement** over statistical baselines with proper time-series validation (no data leakage).

**Built For**: Data scientists, ML engineers, and operations teams who need reliable demand forecasting at scale.

---

## Features

- **Multi-Step Direct Forecasting** — Generates full 28-day forecast horizons in a single forward pass, eliminating error accumulation from iterative predictions

- **Entity Embedding Layer** — Learns dense representations for products, stores, categories, and departments, capturing hierarchical relationships automatically

- **Leakage-Safe Feature Engineering** — Implements expanding-window calculations for rolling statistics, ensuring validation metrics reflect true out-of-sample performance

- **GPU-Accelerated Training** — Full CUDA support with memory growth optimization, achieving 10x speedup over CPU execution

- **Intermittent Demand Handling** — Custom loss functions (Huber, Weighted MAE) specifically designed for sparse retail data with zero-inflation

- **Modular Pipeline Architecture** — Eight-phase execution system with checkpointing, logging, and graceful error recovery

- **Experiment Tracking** — Built-in variant comparison system for hyperparameter tuning with automated visualization generation

---

## Tech Stack

<div align="center">

### Core

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)

### Data & ML

[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![PyArrow](https://img.shields.io/badge/PyArrow-4285F4?style=for-the-badge&logo=apache&logoColor=white)](https://arrow.apache.org)

### Visualization

[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge&logo=plotly&logoColor=white)](https://matplotlib.org)
[![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://seaborn.pydata.org)

### Infrastructure

[![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![cuDNN](https://img.shields.io/badge/cuDNN-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cudnn)

</div>

---

## Architecture

### System Overview

The forecasting engine processes raw sales data through a multi-stage pipeline, transforming time-series records into sequence tensors for LSTM consumption.

```mermaid
flowchart TB
    subgraph Input["Data Ingestion"]
        A[("Sales Data\n30K+ Products")] --> B["Stratified\nSampling"]
        C[("Calendar\nMetadata")] --> D["Feature\nJoining"]
        E[("Price\nHistory")] --> D
        B --> D
    end
    
    subgraph Processing["Feature Engineering"]
        D --> F["Lag Features\n1, 7, 14, 28d"]
        D --> G["Rolling Stats\nμ, σ, max, min"]
        D --> H["Intermittency\nMetrics"]
        D --> I["Calendar\nEncoding"]
        F & G & H & I --> J["Feature\nScaling"]
    end
    
    subgraph Model["LSTM Network"]
        J --> K["Sequence\nGeneration"]
        K --> L["Entity\nEmbeddings"]
        L --> M["LSTM\n128 → 64"]
        M --> N["Dense\n64 → 32 → 28"]
    end
    
    subgraph Output["Forecast Output"]
        N --> O["28-Day\nPredictions"]
        O --> P["Evaluation\nMetrics"]
        O --> Q["Visualization\nSuite"]
    end
    
    style Input fill:#FF006E15,stroke:#FF006E
    style Processing fill:#8B5CF615,stroke:#8B5CF6
    style Model fill:#00D9FF15,stroke:#00D9FF
    style Output fill:#FF006E15,stroke:#FF006E
```

### Neural Network Architecture

```mermaid
flowchart LR
    subgraph Inputs
        A["Numerical\nSequence\n(28 × 32)"]
        B["Product ID"]
        C["Store ID"]
        D["Category ID"]
        E["Dept ID"]
    end
    
    subgraph Embeddings
        B --> F["Emb 32d"]
        C --> G["Emb 16d"]
        D --> H["Emb 8d"]
        E --> I["Emb 8d"]
        F & G & H & I --> J["Concat\n64d"]
        J --> K["Repeat\n28×"]
    end
    
    subgraph LSTM["LSTM Layers"]
        A --> L["Concat"]
        K --> L
        L --> M["LSTM 128\nreturn_seq"]
        M --> N["LSTM 64"]
    end
    
    subgraph Dense["Dense Head"]
        N --> O["Dense 64\nReLU"]
        O --> P["Dropout 0.2"]
        P --> Q["Dense 32\nReLU"]
        Q --> R["Dense 28\nReLU"]
    end
    
    R --> S(["Forecast\n28 days"])
    
    style Inputs fill:#FF006E15,stroke:#FF006E
    style Embeddings fill:#8B5CF615,stroke:#8B5CF6
    style LSTM fill:#00D9FF15,stroke:#00D9FF
    style Dense fill:#FF006E15,stroke:#FF006E
```

### Data Flow & Temporal Validation

```mermaid
gantt
    title Chronological Train/Val/Test Split (No Leakage)
    dateFormat  YYYY-MM-DD
    axisFormat  %Y
    
    section Timeline
    Training Data (73%)      :done, train, 2011-01-29, 2014-11-01
    Validation Data (13%)    :active, val, 2014-11-01, 2015-07-01
    Test Data (14%)          :crit, test, 2015-07-01, 2016-06-19
```

### Model Configuration

| Component | Specification |
|-----------|--------------|
| **Input Sequence** | 28 timesteps × 32 features |
| **Output Horizon** | 28-day direct forecast |
| **LSTM Layers** | 128 → 64 units with dropout |
| **Dense Layers** | 64 → 32 → 28 units |
| **Total Parameters** | 188,012 |
| **Embedding Dimensions** | Product: 32, Store: 16, Category: 8, Dept: 8 |
| **Optimizer** | Adam (lr=0.001, decay schedule) |
| **Loss Function** | MAE (with Huber/Weighted variants) |
| **Regularization** | Dropout 0.2, Early Stopping (patience=15) |

---

## Results

### Performance Summary

<div align="center">

| Model Variant | Test MAE | Test RMSE | Improvement | Training Time |
|:--------------|:--------:|:---------:|:-----------:|:-------------:|
| **GPU Baseline** | **1.325** | **3.089** | **+3.7%** | 46 min |
| Weighted MAE | 1.329 | 3.060 | +3.4% | 84 min |
| Larger Model | 1.360 | 3.292 | +1.2% | 166 min |
| Huber Loss | 1.370 | 3.138 | +0.4% | 54 min |

</div>

### Baseline Comparison

```mermaid
xychart-beta
    title "MAE Comparison: LSTM vs Statistical Baselines"
    x-axis ["Seasonal Naive", "Naive", "Moving Avg", "LSTM (Ours)"]
    y-axis "Mean Absolute Error" 1.0 --> 2.1
    bar [1.97, 1.88, 1.66, 1.33]
```

| Method | Test MAE | vs LSTM |
|--------|:--------:|:-------:|
| Seasonal Naive (7-day) | 1.972 | +30.2% worse |
| Naive (Last Value) | 1.876 | +26.6% worse |
| Moving Average (28-day) | 1.658 | +17.0% worse |
| **LSTM (Ours)** | **1.325** | — |

### Performance by Forecast Horizon

<div align="center">
<img src="results/horizon_comparison.png" alt="Horizon Analysis" width="600"/>
</div>

| Horizon | MAE | Degradation |
|---------|:---:|:-----------:|
| Days 1-7 | 1.314 | — |
| Days 8-14 | 1.341 | +2.1% |
| Days 15-21 | 1.361 | +3.6% |
| Days 22-28 | 1.488 | +13.3% |

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (optional, for GPU acceleration)
- 16GB RAM minimum
- 50GB disk space for data

### Installation

```bash
# Clone the repository
git clone https://github.com/ponderrr/m5-forecasting.git
cd m5-forecasting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Data Setup

Download the M5 dataset from [Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy/data) and place files in `data/m5/`:

```
data/m5/
├── sales_train_validation.csv
├── calendar.csv
└── sell_prices.csv
```

### Running the Pipeline

```bash
# Full pipeline execution
python src/run_pipeline.py

# Run overnight experiment suite
python src/overnight_experiments.py
```

### GPU Verification

```python
import tensorflow as tf
print(f"GPUs Available: {len(tf.config.list_physical_devices('GPU'))}")
print(f"CUDA Built: {tf.test.is_built_with_cuda()}")
```

---

## Documentation

### Pipeline Phases

```mermaid
flowchart LR
    P1["1. EDA"] --> P2["2. Preprocessing"]
    P2 --> P3["3. Baselines"]
    P3 --> P4["4. Model Build"]
    P4 --> P5["5. Training"]
    P5 --> P6["6. Evaluation"]
    P6 --> P7["7. Two-Stage"]
    P7 --> P8["8. Documentation"]
    
    style P1 fill:#FF006E,color:#fff
    style P2 fill:#8B5CF6,color:#fff
    style P3 fill:#00D9FF,color:#000
    style P4 fill:#FF006E,color:#fff
    style P5 fill:#8B5CF6,color:#fff
    style P6 fill:#00D9FF,color:#000
    style P7 fill:#FF006E,color:#fff
    style P8 fill:#8B5CF6,color:#fff
```

### Feature Engineering

The system generates 32 engineered features per timestep:

**Lag Features**
```python
lag_1, lag_7, lag_14, lag_28  # Historical sales values
```

**Rolling Statistics**
```python
rolling_mean_7, rolling_mean_28   # Moving averages
rolling_std_7, rolling_std_28     # Volatility measures
rolling_max_28, rolling_min_28    # Range indicators
```

**Intermittency Metrics**
```python
days_since_last_sale    # Zero-run length
sale_frequency_7d       # Short-term activity
sale_frequency_28d      # Long-term activity
consecutive_zeros       # Current zero streak
historical_sparsity     # Overall zero percentage
```

**Calendar Encoding**
```python
dow_sin, dow_cos         # Day of week (cyclical)
dom_sin, dom_cos         # Day of month (cyclical)
month_sin, month_cos     # Month (cyclical)
is_weekend, is_holiday   # Binary flags
is_month_start, is_month_end
snap_CA, snap_TX, snap_WI  # SNAP program indicators
```

**Price Features**
```python
sell_price              # Current price
price_change            # Price delta
price_relative          # vs category average
price_volatility        # Historical variance
```

### Configuration

Environment variables and model configuration:

| Variable | Description | Default |
|----------|-------------|---------|
| `SEQ_LENGTH` | Input sequence length | 28 |
| `HORIZON` | Forecast horizon | 28 |
| `BATCH_SIZE` | Training batch size | 64 |
| `LEARNING_RATE` | Initial learning rate | 0.001 |
| `DROPOUT_RATE` | Dropout probability | 0.2 |
| `EARLY_STOP_PATIENCE` | Early stopping patience | 15 |

---

## Project Structure

```
m5-forecasting/
├── src/
│   ├── run_pipeline.py          # Main orchestrator
│   ├── overnight_experiments.py # Experiment suite
│   ├── phase1_eda.py           # Data loading & exploration
│   ├── phase2_preprocessing.py  # Feature engineering
│   ├── phase3_baselines.py      # Statistical baselines
│   ├── phase4_lstm_model.py     # Model architecture
│   ├── phase5_training.py       # Training loop
│   ├── phase6_evaluation.py     # Metrics & visualization
│   ├── phase7_two_stage.py      # Two-stage model
│   └── phase8_documentation.py  # Report generation
│
├── data/                        # Raw data (git-ignored)
│   └── m5/
│
├── models/                      # Trained models (git-ignored)
│   ├── model_config.json
│   ├── model_architecture.txt
│   └── *.keras
│
├── outputs/                     # Processed data (git-ignored)
│   └── *.npy, *.parquet
│
├── results/                     # Experiment results
│   ├── comparison_table.csv
│   ├── *_results.json
│   └── *.png
│
├── eda_visualizations/          # EDA plots
├── evaluation_plots/            # Evaluation plots
├── instructions/                # Experiment documentation
│
├── requirements.txt
├── presentation_outline.md
└── results_summary.md
```

---

## API Reference

### Pipeline Execution

```python
from src.run_pipeline import main

# Execute full pipeline
main()
```

### Model Training

```python
from src.phase5_training import train_model

model, history = train_model(
    X_train, y_train,
    X_val, y_val,
    config=model_config,
    epochs=100,
    batch_size=64
)
```

### Prediction

```python
# Load trained model
model = tf.keras.models.load_model('models/best_model.keras')

# Generate forecasts
predictions = model.predict([
    X_numerical,      # (batch, 28, 32)
    product_ids,      # (batch, 1)
    store_ids,        # (batch, 1)
    category_ids,     # (batch, 1)
    dept_ids          # (batch, 1)
])
# Output: (batch, 28) - 28-day forecasts
```

---

## Performance Optimization

### GPU Memory Management

```python
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### Batch Size Tuning

| GPU VRAM | Recommended Batch Size |
|----------|:----------------------:|
| 8 GB | 32 |
| 12 GB | 64 |
| 16 GB+ | 128 |

### Training Time Estimates

| Configuration | Time (500 products) |
|--------------|:-------------------:|
| CPU Only | ~8 hours |
| RTX 3060 | ~50 min |
| RTX 4080 | ~30 min |

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with precision for production forecasting**

[![GitHub](https://img.shields.io/badge/GitHub-ponderrr-FF006E?style=for-the-badge&logo=github)](https://github.com/ponderrr)

</div>
