"""Feature extraction: raw flattened matrix (671) and 83 statistical features."""
import numpy as np
from scipy.stats import skew, kurtosis
from .config import ZERO_DOPPLER, N_RANGE, N_DOPPLER

GLOBAL_NAMES = ["mean", "std", "max", "min", "median", "range", "log_energy", "skewness",
                "kurtosis", "zeroDoppler_mean", "zeroDoppler_contrast"]
STAT_NAMES = GLOBAL_NAMES + [f"range_{i}" for i in range(N_RANGE)] + [f"doppler_{j}" for j in range(N_DOPPLER)]


def raw_features(X):
    """Flatten each 11 x 61 matrix into 671 values."""
    return X.reshape(len(X), -1)


def stat_features(X):
    """11 global statistics + 11 range-profile + 61 Doppler-profile features = 83."""
    X = np.asarray(X, dtype=np.float64)
    f = X.reshape(len(X), -1)
    lin = 10 ** (f / 10)                                   # dB -> linear power for the energy feature
    zd = X[:, :, ZERO_DOPPLER].mean(1)                     # mean of the zero-Doppler column
    others = np.delete(X, ZERO_DOPPLER, axis=2).mean((1, 2))
    global_f = np.c_[f.mean(1), f.std(1), f.max(1), f.min(1), np.median(f, 1), f.max(1) - f.min(1),
                     np.log10(lin.sum(1)), skew(f, 1), kurtosis(f, 1), zd, zd - others]
    return np.c_[global_f, X.mean(2), X.mean(1)]           # + range profile + Doppler profile


def build(X, feature_set):
    """Feature matrix for a feature set name: 'raw', 'pca' (raw input, PCA is in the pipeline) or 'stat'."""
    return stat_features(X) if feature_set == "stat" else raw_features(X)
