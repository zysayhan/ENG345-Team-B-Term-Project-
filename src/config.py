"""Project-wide settings: paths, classes and random seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"              # extracted Kaggle archive (contains Cars/, Drones/, People/)
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models" / "saved_models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"

CLASSES = ["Cars", "People"]                 # project scope: Drones are excluded
N_RANGE, N_DOPPLER = 11, 61                  # each sample is an 11 x 61 range-Doppler matrix
ZERO_DOPPLER = 30                            # centre Doppler cell = zero radial velocity
SEED = 42
N_FOLDS = 5
