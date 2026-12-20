"""Why we split by recording session: compare a random split with the session-grouped split.

Run:  python -m src.leakage_check     -> results/leakage.json
Uses the tuned hyperparameters from results/cv_results.json and the same test-set size.
"""
import json
import numpy as np
from sklearn.model_selection import train_test_split
from . import config
from .data_processing import load_dataset, session_split
from .features import build
from .models import make_pipeline, MODEL_NAMES, FEATURE_SETS
from .evaluation import fit_and_score


def main():
    X, y, groups = load_dataset()
    tr, te = session_split(y, groups)
    rtr, rte = train_test_split(np.arange(len(y)), test_size=len(te), stratify=y, random_state=config.SEED)
    cv = json.loads((config.RESULTS_DIR / "cv_results.json").read_text())
    out = {"random_split_sessions_in_both": len(set(groups[rtr]) & set(groups[rte])),
           "grouped_split_sessions_in_both": len(set(groups[tr]) & set(groups[te])), "models": []}
    for r in cv:
        m = [k for k, v in MODEL_NAMES.items() if v == r["model"]][0]
        fs = [k for k, v in FEATURE_SETS.items() if v == r["features"]][0]
        if fs != "stat":
            continue
        params = {f"clf__{k}": v for k, v in r["best_params"].items()}
        F = build(X, fs)
        a, _ = fit_and_score(make_pipeline(m, fs).set_params(**params), F[rtr], y[rtr], F[rte], y[rte])
        b, _ = fit_and_score(make_pipeline(m, fs).set_params(**params), F[tr], y[tr], F[te], y[te])
        out["models"].append({"model": r["model"], "features": r["features"],
                              "random_split_accuracy": a["accuracy"], "session_split_accuracy": b["accuracy"]})
        print(out["models"][-1])
    (config.RESULTS_DIR / "leakage.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
