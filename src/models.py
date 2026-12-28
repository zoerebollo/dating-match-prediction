"""Classifier definitions. Defaults match the initial experiments."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.preprocessing import SEED


def logistic(**kw):
    return LogisticRegression(**{"max_iter": 2000, "random_state": SEED, **kw})


def baseline_models():
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": logistic(),
        "logistic_L1": logistic(penalty="l1", solver="liblinear"),
        "logistic_balanced": logistic(class_weight="balanced"),
        "linear_SVM": SVC(kernel="linear"),
        "linear_SVM_balanced": SVC(kernel="linear", class_weight="balanced"),
        "RBF_SVM": SVC(),
        "RBF_balanced": SVC(class_weight="balanced"),
    }


def downstream_models():
    """The two models used to compare feature sets."""
    return {"logistic": logistic(), "RBF_SVM": SVC()}


def tuning_grids():
    """name -> (estimator, grid) for nested cross-validation."""
    weights = [None, "balanced"]
    return {
        "logistic": (logistic(solver="liblinear"), {
            "C": [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100], "penalty": ["l1", "l2"], "class_weight": weights}),
        "linear_SVM": (SVC(kernel="linear"), {"C": [1e-3, 1e-2, 1e-1, 1], "class_weight": weights}),
        "RBF_SVM": (SVC(), {
            "C": [1e-2, 1e-1, 1, 10, 100], "gamma": [1e-4, 1e-3, 1e-2, 1e-1], "class_weight": weights}),
    }
