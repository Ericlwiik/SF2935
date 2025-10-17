# SF2935 Heart Failure Prediction

Course project for SF2935 Modern Methods of Statistical Learning. The goal is to predict heart disease failure from the Kaggle "Heart Failure Prediction" dataset using a collection of classical machine-learning models and a simple neural network baseline. This README describes exactly what lives in the repository, how to set up the environment, where to find the final report, and how to reproduce every experiment.

## GitHub Repository
- Primary repository (to reference in the report): https://github.com/Ericlwiik/SF2935

## Repository Layout
- `README.md` – project overview and reproduction instructions.
- `requirements.txt` – pinned Python dependencies for all notebooks.
- `Models/` – Jupyter notebooks for each modelling approach (k-NN variants, SVM, Random Forest, AdaBoost, Gaussian Process, Neural Network).
- `reports/final_report/report.md` – course report draft/final submission source.
- `src/heart_failure/data/heart.csv` – local copy of the Kaggle dataset used in the experiments.

No additional scripts or configuration files are required; reproduction happens entirely through the notebooks inside `Models/`.

## Environment Setup
Execute the steps below on macOS, Linux, or WSL. Conda users can adapt the commands to `conda` if preferred.

1. Clone the repository: `git clone https://github.com/Ericlwiik/SF2935.git`
2. Navigate into the project: `cd SF2935`
3. Create a clean environment: `python3 -m venv .venv`
4. Activate it (macOS/Linux): `source .venv/bin/activate`
5. Upgrade pip (optional but recommended): `pip install --upgrade pip`
6. Install all required packages: `pip install -r requirements.txt`

The `requirements.txt` file pins versions of NumPy, pandas, scikit-learn, matplotlib, seaborn, PyTorch, JupyterLab, and the Kaggle API—exactly the stack used in the notebooks.

## Data Acquisition
1. Download `heart.csv` from https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
2. Place the CSV at `src/heart_failure/data/heart.csv`.

The notebooks assume this exact relative path when loading the data. No additional preprocessing is necessary; each notebook handles its own train/test splitting and encoding.

## Notebook Guide
Launch JupyterLab (`jupyter lab`) or the classic notebook interface (`jupyter notebook`) from the project root after the environment is active. Run the notebooks from top to bottom to reproduce the reported metrics.

- `Models/kNN.ipynb` – baseline k-nearest neighbours classifier with default hyperparameters.
- `Models/k-NN with PCA.ipynb` – k-NN preceded by PCA dimensionality reduction.
- `Models/k-NN ny.ipynb` – extended k-NN exploration including tuning with `GridSearchCV` and comparisons to tree ensembles.
- `Models/randomforest.ipynb` – random forest workflow with evaluation metrics and feature importance plots.
- `Models/adaboost.ipynb` – AdaBoost classifier with preprocessing pipeline and diagnostics.
- `Models/SVM.ipynb` – support vector machine (RBF kernel) with scaling, grid search, and cross-validation.
- `Models/GaussianProcess.ipynb` – Gaussian Process classifier variant; includes discussion of computational cost.
- `Models/NeuralNetworks.ipynb` – PyTorch multilayer perceptron baseline with stratified folds and performance tracking.

Each notebook saves intermediate figures and confusion matrices inline. If you need to export artefacts (e.g., CSV files with predictions), rerun the final cells and save manually from the notebook interface.

## Reproducing Reported Results
Follow these steps to mirror the lab output referenced in the final report:

1. Complete the environment setup and data acquisition steps above.
2. Start JupyterLab in the repository root: `jupyter lab`
3. For each notebook listed under `Models/`, run all cells sequentially. Seed values are fixed within the notebooks to keep results deterministic.
4. Record key metrics (accuracy, F1, Recall, confusion matrices) from the notebook outputs for inclusion in the final report.
5. (Optional) If you modify hyperparameters, document the change in a new markdown cell so others can trace the variation.

