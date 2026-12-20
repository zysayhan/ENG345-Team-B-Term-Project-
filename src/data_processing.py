"""Loading the RAD-DAR CSV files, quality checks and the session-grouped train/test split."""
import hashlib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from . import config


def list_class_files(root, cls):
    """All CSV files of one class; each sub-folder is one recording session."""
    return sorted((root / cls).glob("*/*.csv"))


def load_matrix(path):
    """Read one sample: an 11 x 61 matrix of received power in dB."""
    return np.loadtxt(path, delimiter=",")


def load_dataset(root=config.RAW_DIR, classes=config.CLASSES, cache=True):
    """Return X (n, 11, 61), y (0 = Cars, 1 = People) and session groups.

    The result is cached in data/processed so later runs do not re-read 12,420 CSV files.
    """
    cache_file = config.PROCESSED_DIR / "radar_cars_people.npz"
    if cache and cache_file.exists():
        d = np.load(cache_file)
        return d["X"], d["y"], d["groups"]
    X, y, groups = [], [], []
    for label, cls in enumerate(classes):
        for p in list_class_files(root, cls):
            X.append(load_matrix(p))
            y.append(label)
            groups.append(f"{cls}/{p.parent.name}")
    X, y, groups = np.array(X, dtype=np.float64), np.array(y), np.array(groups)
    if cache:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, X=X, y=y, groups=groups)
    return X, y, groups


def quality_report(X, y, groups):
    """Basic data-quality numbers used in the report."""
    hashes = {hashlib.md5(m.tobytes()).hexdigest() for m in X}
    return {
        "n_samples": int(len(X)),
        "shape": list(X.shape[1:]),
        "n_values": int(X.size),
        "n_nan": int(np.isnan(X).sum()),
        "n_inf": int(np.isinf(X).sum()),
        "n_duplicate_matrices": int(len(X) - len(hashes)),
        "min_db": float(X.min()),
        "max_db": float(X.max()),
        "class_counts": np.bincount(y).tolist(),
        "sessions_per_class": [len(set(groups[y == c])) for c in range(len(config.CLASSES))],
    }


def check_duplicate_copy(root=config.RAW_DIR):
    """The Kaggle archive contains the dataset twice (root and data/). Compare both copies byte by byte."""
    same = diff = missing = 0
    for cls in ["Cars", "Drones", "People"]:
        for p in list_class_files(root, cls):
            q = root / "data" / p.relative_to(root)
            if not q.exists():
                missing += 1
            elif hashlib.md5(p.read_bytes()).digest() == hashlib.md5(q.read_bytes()).digest():
                same += 1
            else:
                diff += 1
    return {"identical": same, "different": diff, "missing_in_copy": missing}


def session_split(y, groups, seed=config.SEED):
    """~80/20 split in which no recording session appears in both sets."""
    sgk = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
    tr, te = next(sgk.split(np.zeros(len(y)), y, groups))
    assert not set(groups[tr]) & set(groups[te]), "a session leaked into both sets"
    return tr, te


def cv_splitter(seed=config.SEED):
    """5-fold session-grouped, stratified CV used for all hyperparameter tuning."""
    return StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
