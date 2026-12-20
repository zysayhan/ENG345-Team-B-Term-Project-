"""Model pipelines and hyperparameter grids.

Scaling and PCA live inside the pipeline, so they are fitted on the training folds only (no leakage).
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from .config import SEED

MODEL_NAMES = {"knn": "k-NN", "dt": "Decision Tree", "rf": "Random Forest"}
FEATURE_SETS = {"raw": "Raw (671)", "pca": "PCA (95% var.)", "stat": "Statistical (83)"}
PCA_VARIANCE = 0.95

GRIDS = {
    "knn": {"clf__n_neighbors": [1, 3, 5, 7, 9, 15, 21],
            "clf__metric": ["euclidean", "manhattan"],
            "clf__weights": ["uniform", "distance"]},
    "dt": {"clf__max_depth": [None, 5, 10, 20],
           "clf__criterion": ["gini", "entropy"],
           "clf__min_samples_split": [2, 10, 20]},
    "rf": {"clf__n_estimators": [100, 300],
           "clf__max_depth": [None, 20],
           "clf__min_samples_split": [2, 10]},
}


def make_estimator(model):
    if model == "knn":
        return KNeighborsClassifier()
    if model == "dt":
        return DecisionTreeClassifier(random_state=SEED)
    if model == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=1)
    if model == "baseline":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(model)


def make_pipeline(model, feature_set):
    """StandardScaler (+ PCA) + classifier. Trees on statistical features need no scaling."""
    steps = []
    if feature_set in ("raw", "pca") or model == "knn":
        steps.append(("scale", StandardScaler()))
    if feature_set == "pca":
        steps.append(("pca", PCA(n_components=PCA_VARIANCE, random_state=SEED)))
    steps.append(("clf", make_estimator(model)))
    return Pipeline(steps)
