"""End-to-end experiment: data checks, PCA analysis, default vs tuned models, final test evaluation.

Run from the project root:   python -m src.train
Outputs go to results/ (JSON/CSV) and models/ (fitted pipelines).
"""
import json, time
import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from . import config
from .data_processing import load_dataset, quality_report, check_duplicate_copy, session_split, cv_splitter
from .features import build
from .models import GRIDS, MODEL_NAMES, FEATURE_SETS, make_pipeline
from .evaluation import fit_and_score

DEFAULTS = {"knn": {"clf__n_neighbors": 5}, "dt": {}, "rf": {"clf__n_estimators": 200}}


def save_json(obj, name):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / name, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def main():
    t0 = time.time()
    X, y, groups = load_dataset()
    summary = quality_report(X, y, groups)
    if (config.RAW_DIR / "data").exists():
        summary["duplicate_copy_check"] = check_duplicate_copy()
    tr, te = session_split(y, groups)
    summary.update(n_train=len(tr), n_test=len(te), train_sessions=len(set(groups[tr])),
                   test_sessions=len(set(groups[te])), train_class_counts=np.bincount(y[tr]).tolist(),
                   test_class_counts=np.bincount(y[te]).tolist())
    save_json(summary, "data_summary.json"); print(summary, flush=True)

    feats = {fs: build(X, fs) for fs in FEATURE_SETS}

    # PCA on the standardized raw training data: how many components keep 95% of the variance?
    pca = PCA(random_state=config.SEED).fit(StandardScaler().fit_transform(feats["raw"][tr]))
    cum = np.cumsum(pca.explained_variance_ratio_)
    save_json({"cumulative_variance": cum.tolist(),
               "n_components": {str(v): int(np.searchsorted(cum, v) + 1) for v in (0.80, 0.90, 0.95, 0.99)}}, "pca.json")

    rows, cv_rows, preds = [], [], {}
    # 1) majority-class baseline
    m, _ = fit_and_score(make_pipeline("baseline", "raw"), feats["raw"][tr], y[tr], feats["raw"][te], y[te])
    rows.append(dict(model="Baseline (majority)", features="-", setting="baseline", **m))

    for fs in ["stat", "pca", "raw"]:
        F = feats[fs]
        for model in ["knn", "dt", "rf"]:
            # 2) default hyperparameters (as in the progress report)
            pipe = make_pipeline(model, fs).set_params(**DEFAULTS[model])
            m, _ = fit_and_score(pipe, F[tr], y[tr], F[te], y[te])
            rows.append(dict(model=MODEL_NAMES[model], features=FEATURE_SETS[fs], setting="default", **m))
            # 3) grid search with 5-fold session-grouped CV on the training set only
            t = time.time()
            gs = GridSearchCV(make_pipeline(model, fs), GRIDS[model], cv=cv_splitter(), scoring="f1_macro",
                              n_jobs=2, refit=False)
            gs.fit(F[tr], y[tr], groups=groups[tr])
            i = gs.best_index_
            cv_rows.append(dict(model=MODEL_NAMES[model], features=FEATURE_SETS[fs],
                                best_params={k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                                cv_f1_mean=gs.cv_results_["mean_test_score"][i], cv_f1_std=gs.cv_results_["std_test_score"][i],
                                cv_f1_folds=[gs.cv_results_[f"split{k}_test_score"][i] for k in range(config.N_FOLDS)],
                                n_combinations=len(gs.cv_results_["params"]), search_seconds=time.time() - t))
            # 4) refit the best setting on the whole training set, evaluate once on the test set
            best = make_pipeline(model, fs).set_params(**gs.best_params_)
            m, pred = fit_and_score(best, F[tr], y[tr], F[te], y[te])
            if fs == "pca":
                m["pca_components"] = int(best.named_steps["pca"].n_components_)
            rows.append(dict(model=MODEL_NAMES[model], features=FEATURE_SETS[fs], setting="tuned", **m))
            preds[f"{model}_{fs}"] = pred.tolist()
            config.MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump(best, config.MODELS_DIR / f"{model}_{fs}.joblib")
            print(f"{model} {fs} cv_f1={cv_rows[-1]['cv_f1_mean']:.4f} best={cv_rows[-1]['best_params']} "
                  f"test_acc={m['accuracy']:.4f} ({time.time() - t:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "test_results.csv", index=False)
            save_json(cv_rows, "cv_results.json")

    # final model = best mean CV F1 (chosen without looking at the test set)
    final = max(cv_rows, key=lambda r: r["cv_f1_mean"])
    key = [k for k, v in MODEL_NAMES.items() if v == final["model"]][0] + "_" + \
          [k for k, v in FEATURE_SETS.items() if v == final["features"]][0]
    save_json({"final_model": key, "selected_by": "highest mean CV macro F1 on the training set",
               "test_indices": te.tolist(), "y_test": y[te].tolist(), "predictions": preds}, "predictions.json")
    joblib.dump(joblib.load(config.MODELS_DIR / f"{key}.joblib"), config.MODELS_DIR / "final_model.joblib")
    print("final model:", key, f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
