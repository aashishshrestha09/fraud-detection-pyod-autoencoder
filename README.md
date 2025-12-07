# Fraud Detection using PyOD AutoEncoder

This project implements a fraud detection system using AutoEncoder from the PyOD library to detect fraudulent credit card transactions by identifying anomalies through reconstruction errors.

## Project Structure

```text
fraud-detection-pyod-autoencoder/
├── data/                              # Data directory
│   └── creditcard.csv                 # Dataset (download from Kaggle)
├── output/                            # Output directory
│   └── fraud_detection_results.png    # Generated visualizations
├── src/                               # Python source code (package)
│   ├── __init__.py
│   ├── fraud_detection_autoencoder.py # Core module
│   └── main.py                        # Entrypoint
├── requirements.txt                   # Project dependencies
├── dev-requirements.txt               # Development dependencies
├── Makefile                           # Build automation
├── README.md                          # Project documentation
└── .gitignore                         # Git ignore rules
```

## Dataset

**Credit Card Fraud Detection Dataset** from Kaggle:

- **Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/whenamancodes/fraud-detection)
- Download `creditcard.csv` and place it in the `data/` directory

### About the Data

- Transactions by European cardholders from September 2013; two days of data.
- 284,807 transactions total with 492 frauds (≈0.172% — highly imbalanced).
- Features `V1`–`V28` are PCA components; `Time` and `Amount` are raw.
- Target `Class`: 1 = fraud, 0 = normal.
- For severe imbalance, prefer Area Under the Precision–Recall Curve (AUPRC) over accuracy.

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

```bash
# Clone the repository
git clone https://github.com/aashishshrestha09/fraud-detection-pyod-autoencoder
cd fraud-detection-pyod-autoencoder

# Using Makefile (recommended)
make venv
make deps

# Optional: install dev tools
make dev-install
```

## Usage

```bash
# Run via Makefile
make run

# Or run via module directly
venv/bin/python -m src.main
```

The script will:

- Load and preprocess the dataset from `data/`
- Train the AutoEncoder model
- Generate predictions and evaluation metrics
- Create visualizations in `output/fraud_detection_results.png`
- Display a comprehensive summary report

## How It Works

The AutoEncoder learns to reconstruct normal transactions with low error. High reconstruction error indicates anomalies (potential fraud).

Output generated:

- `output/fraud_detection_results.png`: Confusion matrix, ROC, PR curve, score distribution.

## Evaluation

The model reports:

- ROC-AUC and Average Precision (AUPRC preferred due to imbalance).
- Precision, Recall, F1-Score.
- Confusion Matrix.
- Precision-Recall and ROC curves.

### Makefile Targets

- `make venv`: Create virtual environment.
- `make deps`: Install runtime dependencies.
- `make install`: Alias to `deps` (after `venv`).
- `make run`: Execute the workflow and generate outputs.
- `make dev-install`: Install dev tools (`black`, `pyflakes`).
- `make format` / `make format-check`: Format or check `src/`.
- `make lint`: Lint `src/`.
- `make check`: Show versions and key packages.
- `make clean`: Remove venv and caches.
