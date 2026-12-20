"""Metrics and plots."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from .config import CLASSES

BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
CLASS_COLORS = {"Cars": "#257de0", "People": "#00b894"}


def metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, rc, _, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f1,
            "recall_cars": rc[0], "recall_people": rc[1],
            "confusion": confusion_matrix(y_true, y_pred).tolist()}


def fit_and_score(model, Xtr, ytr, Xte, yte):
    """Fit on the training set, predict the test set, and time both steps."""
    t = time.perf_counter(); model.fit(Xtr, ytr); fit_s = time.perf_counter() - t
    t = time.perf_counter(); pred = model.predict(Xte); pred_s = time.perf_counter() - t
    m = metrics(yte, pred)
    m.update(fit_seconds=fit_s, predict_ms_per_sample=pred_s / len(Xte) * 1000)
    return m, pred


def plot_confusion(cm, title, ax):
    cm = np.asarray(cm); cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap=BLUE_SEQ, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j] * 100:.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > .5 else "#191919")
    ax.set_xticks(range(2), CLASSES); ax.set_yticks(range(2), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=8)
