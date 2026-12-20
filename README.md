# Radar-Based Classification of Cars and People (RAD-DAR)

ENG345 Machine Learning term project — **Team B**
Halime Nisa Aygün (230102002016) · Zeynep Sude Ayhan (220102002069)

Binary classification of radar returns into **Cars** and **People** with classical machine learning
(k-NN, Decision Tree, Random Forest) on the Real Doppler RAD-DAR Database. Each sample is an
11 × 61 range-Doppler matrix (11 range cells × 61 Doppler cells, received power in dB).

## Main result

| | |
|---|---|
| Final model | Random Forest on 83 statistical features (300 trees, min. samples per split 10) |
| How it was chosen | highest mean macro F1 in 5-fold session-grouped cross-validation on the training set (0.972 ± 0.010) |
| Held-out test set (11 unseen recording sessions, 2,463 samples) | accuracy 97.7 %, macro F1 0.977, recall Cars 96.4 %, recall People 98.9 % |
| Baseline (always "People") | accuracy 53.2 %, macro F1 0.347 |

All numbers are produced by the code in this repository (`results/`, `notebooks/`).

## Project structure

```
├── README.md
├── requirements.txt
├── data/
│   ├── raw/            # extracted Kaggle archive (not in the repo, see data/raw/README.md)
│   └── processed/      # cached NumPy array, created automatically
├── notebooks/
│   ├── 01_exploration.ipynb   # data checks and EDA figures
│   ├── 02_preprocessing.ipynb # labelling, session split, features, scaling/PCA, saves data/processed/features.npz
│   ├── 03_modeling.ipynb      # result tables and figures (reads results/)
│   └── 04_demo.ipynb          # live demo for the presentation (no training needed)
├── src/
│   ├── config.py              # paths, classes, seed
│   ├── data_processing.py     # loading, quality checks, session-grouped split
│   ├── features.py            # raw (671) and statistical (83) features
│   ├── models.py              # pipelines (scaler, PCA, classifier) and hyperparameter grids
│   ├── evaluation.py          # metrics and plots
│   ├── train.py               # full experiment: PCA analysis, default vs tuned models, test evaluation
│   ├── leakage_check.py       # random split vs session-grouped split
│   ├── extra_analysis.py      # validation curves and learning curve
│   └── demo.py                # live demo: predict new samples with the final model
├── models/
│   └── saved_models/   # fitted pipelines (only final_model.joblib is kept in the repo)
├── results/            # JSON/CSV outputs of train.py and leakage_check.py
├── reports/            # final report and figures
└── presentations/      # presentation slides
```

## Dependencies

| Package | Used for | Tested version |
|---|---|---|
| numpy, scipy | loading data, statistical features | 2.5, 1.18 |
| pandas | result tables | 3.0 |
| scikit-learn | models, PCA, grid search, metrics | 1.9 |
| matplotlib | figures | 3.11 |
| joblib | saving and loading models | (with scikit-learn) |
| jupyter | notebooks | any recent |

All are listed in `requirements.txt`. Python 3.10 or newer is recommended.

## Setup

Tested with Python 3.13, scikit-learn 1.9, NumPy 2.5, SciPy 1.18, pandas 3.0, matplotlib 3.11.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset from Kaggle (https://www.kaggle.com/datasets/iroldan/real-doppler-raddar-database)
and extract it into `data/raw/` so that `data/raw/Cars/`, `data/raw/People/` (and `data/raw/Drones/`) exist.

## How to run

Run everything from the project root.

```bash
python -m src.train            # ~35-40 min on 2 CPU cores: grid searches for 3 models x 3 feature sets
python -m src.leakage_check    # ~1 min
python -m src.extra_analysis   # ~3 min: validation curves and learning curve
jupyter notebook notebooks/    # run 01_exploration, 02_preprocessing and 03_modeling to regenerate the figures
```

### Demo

**In Jupyter (used in the presentation):** open `notebooks/04_demo.ipynb` and run the cells from top to bottom.
It classifies single CSV files, random frames from the unseen test sessions and a whole recording (majority vote).

**From the command line:**

```bash
# predict one or more CSV files
python -m src.demo --file data/raw/Cars/15-42/001.csv data/raw/People/12-43f/001.csv
# predict random samples from the held-out test sessions and compare with the true label
python -m src.demo --random 6
```

`--random` needs the dataset in `data/raw/`, `results/predictions.json` and `models/saved_models/final_model.joblib`; `--file` needs only the CSV files.
The demo prints the predicted class and confidence for each sample and saves a figure to
`reports/figures/demo_predictions.png`.

## Method in short

1. **Data:** Cars (5,720 samples, 27 sessions) and People (6,700 samples, 32 sessions). Drones are out of scope.
   The Kaggle archive contains the dataset twice; a byte-level check confirms the copies are identical, so one is used.
2. **Split:** frames from one recording session are strongly correlated, so the train/test split and all
   cross-validation folds are grouped by session (`StratifiedGroupKFold`, seed 42). No session is in both sets.
3. **Features:** raw values (671), PCA on standardized raw values (95 % variance → 425 components), and
   83 statistical features (11 global statistics, 11-value range profile, 61-value Doppler profile).
4. **Models:** k-NN, Decision Tree and Random Forest, tuned with `GridSearchCV` (macro F1, 5-fold
   session-grouped CV on the training set). Scaling and PCA are inside the pipeline (fitted on training folds only).
5. **Evaluation:** the final model is chosen by CV score; the test set is used once at the end.

## Dataset

Real Doppler RAD-DAR Database (Kaggle, I. Roldán). Data collected with an 8.75 GHz FMCW radar by the
Microwave and Radar Group, Universidad Politécnica de Madrid. See the final report for the full reference.
