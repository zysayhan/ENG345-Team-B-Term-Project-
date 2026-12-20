"""Validation curves (one hyperparameter at a time) and a learning curve for the final model.

Run:  python -m src.extra_analysis     -> results/validation_curves.json, results/learning_curve.json
All curves use 5-fold session-grouped CV on the training set only, with the statistical features.
"""
import json
import numpy as np
from sklearn.model_selection import validation_curve, learning_curve
from . import config
from .data_processing import load_dataset, session_split, cv_splitter
from .features import build
from .models import make_pipeline


def main():
    X, y, groups = load_dataset()
    tr, _ = session_split(y, groups)
    F, yt, gt = build(X, "stat")[tr], y[tr], groups[tr]
    curves = {}
    specs = {
        "knn_k": ("knn", {"clf__metric": "euclidean", "clf__weights": "uniform"}, "clf__n_neighbors", [1, 3, 5, 7, 9, 15, 21, 31, 51]),
        "dt_depth": ("dt", {"clf__criterion": "entropy", "clf__min_samples_split": 10}, "clf__max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]),
        "rf_trees": ("rf", {"clf__min_samples_split": 10}, "clf__n_estimators", [5, 10, 25, 50, 100, 200, 300]),
    }
    for name, (model, fixed, param, values) in specs.items():
        est = make_pipeline(model, "stat").set_params(**fixed)
        tr_s, va_s = validation_curve(est, F, yt, groups=gt, param_name=param, param_range=values,
                                      cv=cv_splitter(), scoring="f1_macro", n_jobs=2)
        curves[name] = {"param": param.replace("clf__", ""), "values": values,
                        "train_mean": tr_s.mean(1).tolist(), "cv_mean": va_s.mean(1).tolist(), "cv_std": va_s.std(1).tolist()}
        print(name, np.round(va_s.mean(1), 4).tolist(), flush=True)
    (config.RESULTS_DIR / "validation_curves.json").write_text(json.dumps(curves, indent=1))

    final = make_pipeline("rf", "stat").set_params(clf__n_estimators=300, clf__min_samples_split=10, clf__max_depth=None)
    sizes, tr_s, va_s = learning_curve(final, F, yt, groups=gt, train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
                                       cv=cv_splitter(), scoring="f1_macro", n_jobs=2, shuffle=True,
                                       random_state=config.SEED)
    lc = {"train_sizes": sizes.tolist(), "train_mean": tr_s.mean(1).tolist(),
          "cv_mean": va_s.mean(1).tolist(), "cv_std": va_s.std(1).tolist()}
    print("learning curve", lc)
    (config.RESULTS_DIR / "learning_curve.json").write_text(json.dumps(lc, indent=1))


if __name__ == "__main__":
    main()
