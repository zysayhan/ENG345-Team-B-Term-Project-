"""Live demo: load radar samples, run the trained final model, show the prediction.

Examples (from the project root):
    python -m src.demo --file data/raw/Cars/15-42/001.csv
    python -m src.demo --random 6            # 6 random samples from the held-out TEST sessions
The figure is saved to reports/figures/demo_predictions.png.
"""
import argparse, json
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config
from .data_processing import load_matrix, load_dataset
from .features import build
from .evaluation import BLUE_SEQ


def load_final_model():
    info = json.loads((config.RESULTS_DIR / "predictions.json").read_text())
    key = info["final_model"]                       # e.g. "rf_stat"
    model = joblib.load(config.MODELS_DIR / "final_model.joblib")
    return model, key.split("_")[1], key, info


def predict(model, feature_set, matrices):
    F = build(np.asarray(matrices, dtype=np.float64), feature_set)
    proba = model.predict_proba(F)
    return proba.argmax(1), proba.max(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="*", help="one or more 11x61 CSV files")
    ap.add_argument("--random", type=int, default=0, help="number of random test-set samples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, fs, key, info = load_final_model()
    print(f"final model: {key}  (selected by {info['selected_by']})")
    mats, truth, names = [], [], []
    for f in args.file or []:
        mats.append(load_matrix(f)); names.append(Path(f).parent.name + "/" + Path(f).name)
        truth.append(Path(f).parts[-3] if len(Path(f).parts) >= 3 else "?")
    if args.random:
        X, y, groups = load_dataset()
        te = np.array(info["test_indices"])
        pick = np.random.default_rng(args.seed).choice(te, args.random, replace=False)
        for i in pick:
            mats.append(X[i]); truth.append(config.CLASSES[y[i]]); names.append(groups[i])
    if not mats:
        ap.error("give --file and/or --random")

    pred, conf = predict(model, fs, mats)
    for n, t, p, c in zip(names, truth, pred, conf):
        print(f"{n:28s} true={t:7s} predicted={config.CLASSES[p]:7s} confidence={c:.2f}")

    cols = min(3, len(mats)); rows = int(np.ceil(len(mats) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.4 * cols, 1.9 * rows), squeeze=False)
    for ax in axs.flat: ax.axis("off")
    for ax, m, n, t, p, c in zip(axs.flat, mats, names, truth, pred, conf):
        ax.axis("on"); ax.imshow(m, aspect="auto", cmap=BLUE_SEQ, vmin=-140, vmax=-60)
        ok = t == config.CLASSES[p]
        ax.set_title(f"{n}\ntrue {t} -> pred {config.CLASSES[p]} ({c:.2f})", fontsize=7,
                     color="#191919" if ok else "#c0392b")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES_DIR / "demo_predictions.png"; fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
