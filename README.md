# SF2935 Heart Failure Prediction

Binary classification project for the SF2935 course (Modern Methods of Statistical Learning). Dataset: Kaggle (fedesoriano) Heart Failure Prediction (approx. 918 × 11, binary target: heart disease presence). This repository provides a clean, reproducible scaffold for experiments with multiple classical ML models (kNN, Random Forest, Gradient Boosting, SVM, MLP, Gaussian Process Classifier) optionally preceded by PCA.

> Dataset link (add once accepted): https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

## Objectives
- Provide a modular, extensible experimentation framework.
- Ensure strict reproducibility (config files + seeds + environment specs).
- Support batch experiment execution and logging of results.

## Repository Structure
```
configs/
  default.yaml          # Global defaults (paths, seed, CV, metrics)
  experiments.yaml      # Batch experiment definitions
experiments/
  protocols/            # High-level protocol descriptions (Markdown / YAML)
  runs/                 # Auto-created run metadata per experiment
  results/              # Aggregated CSV/JSON metrics and artifacts
reports/
  final_report/report.md
scripts/
  run_experiments.py    # Execute all experiments defined in configs/experiments.yaml
  reproduce.py          # End-to-end reproduction (env check, data fetch, experiments)
src/heart_failure/
  data/                 # Data access & ingestion utilities
  features/             # Feature engineering, transformers, PCA pipelines
  models/               # Model registry & hyperparameter grids
  utils/                # Generic helpers (config loading, logging, metrics)
tests/                  # Basic smoke tests for scaffold
.github/workflows/      # CI (lint + tests + formatting)
```

## Quick Start
Choose one of the following environment setup methods.

### 1. Conda (recommended)
```
conda create -n sf2935-hf python=3.11 -y
conda activate sf2935-hf
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Python venv
```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Docker
Build image:
```
docker build -t sf2935-hf:latest .
```
Run container (mount local repo for iterative dev):
```
docker run --rm -it -v $(pwd):/workspace -w /workspace sf2935-hf:latest bash
```
Inside container:
```
python scripts/run_experiments.py --config configs/experiments.yaml
```

## Data Preparation
1. Create directory: `mkdir -p data/raw`
2. Download the Kaggle dataset (after authenticating with the Kaggle API):
```
# Ensure kaggle.json is in ~/.kaggle (chmod 600)
python -m kaggle competitions download -c heart-failure-prediction  # or datasets download fedesoriano/heart-failure-prediction
unzip heart-failure-prediction*.zip -d data/raw
```
3. Place the CSV (e.g. `heart.csv` or similar) in `data/raw/`.

The loader attempts to detect the target column (default: `HeartDisease`).

## Running Experiments
Single batch (all experiments listed in `configs/experiments.yaml`):
```
python scripts/run_experiments.py --config configs/experiments.yaml
```
Specify subset:
```
python scripts/run_experiments.py --config configs/experiments.yaml --only knn_pca rf_default
```
Reproduce full pipeline (data check + experiments):
```
make reproduce
```
Artifacts:
- Per-run metrics JSON: `experiments/runs/<run_id>/metrics.json`
- Aggregated CSV: `experiments/results/aggregate_metrics.csv`

### Neural Network (PyTorch) experiment

Train the feedforward MLP defined in `heart_failure/models/neural_network.py`:

```
python scripts/train_nn.py --config configs/neural_network.yaml
```

The script performs a small hyperparameter sweep with stratified cross-validation and
stores artefacts in the `models/` directory:

- `mlp_heart_failure.pt`: trained PyTorch weights
- `mlp_heart_failure_pipeline.joblib`: preprocessing pipeline (scaler)
- `mlp_heart_failure_metrics.json`: validation & test metrics + loss curves

Cross-validation diagnostics are also saved to
`experiments/results/neural_network_cv_<timestamp>.json`.

## Adding a New Model
1. Implement constructor in `src/heart_failure/models/registry.py`.
2. Add hyperparameter grid (optional) to `MODEL_PARAM_GRIDS`.
3. Reference model in a new experiment block inside `configs/experiments.yaml`.

## Configuration Schema (simplified)
```
seed: 42
paths:
  data: data/raw
  results: experiments/results
  runs: experiments/runs
cv:
  folds: 5
  shuffle: true
  stratify: true
metrics: [accuracy, roc_auc, f1, precision, recall]
```
Each experiment entry in `configs/experiments.yaml` can override any default.

## CI Pipeline
GitHub Actions workflow runs on push / PR:
- Install dependencies
- Ruff (lint) + Black (format check)
- Pytest (unit tests)

## Makefile Targets
```
make install     # pip install -r requirements.txt
make lint        # ruff + black --check
make format      # black + ruff --fix
make test        # pytest (unit tests)
make reproduce   # Full reproduction pipeline
```

## Roadmap / Next Steps
- Add hyperparameter tuning module (Optuna).
- Integrate model explainability (SHAP / permutation importance).
- Add calibration plots & fairness checks.

## License
Add license file (e.g. MIT) as needed.

## Citation
Add any academic references once report is finalized.

---
Generated scaffold – fill in dataset link when repository is public and dataset usage confirmed.
