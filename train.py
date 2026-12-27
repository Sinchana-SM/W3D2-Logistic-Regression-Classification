"""W3D2: binary and multiclass logistic regression practical."""
from pathlib import Path
import inspect
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def save_confusion_matrix(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_logistic(C=1.0, max_iter=5000):
    """Build multinomial/softmax logistic regression across sklearn versions."""
    kwargs = {"solver": "lbfgs", "C": C, "max_iter": max_iter, "random_state": 42}
    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        kwargs["multi_class"] = "multinomial"
    return LogisticRegression(**kwargs)


def evaluate(y_true, y_pred, average="binary"):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


def binary_task():
    df = pd.read_csv(DATA / "breast_cancer.csv")
    X = df.drop(columns=["target"])
    y = df["target"]  # 0=malignant, 1=benign in sklearn's dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = make_pipeline(StandardScaler(), LogisticRegression(
        solver="lbfgs", max_iter=5000, random_state=42
    ))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    # Extract the fitted LogisticRegression step.
    estimator = model[-1]
    print("\\nBINARY LOGISTIC REGRESSION")
    print(f"Intercept: {estimator.intercept_[0]:.6f}")
    print("Coefficients (standardized feature space):")
    for feature, coef in zip(X.columns, estimator.coef_[0]):
        print(f"  {feature}: {coef:.6f}")

    metrics = evaluate(y_test, pred)
    metrics["ROC-AUC"] = roc_auc_score(y_test, proba)
    pd.DataFrame([metrics]).to_csv(OUT / "binary_metrics.csv", index=False)
    pd.DataFrame({"Feature": X.columns, "Coefficient": estimator.coef_[0]}).to_csv(
        OUT / "binary_coefficients.csv", index=False
    )

    cm = confusion_matrix(y_test, pred)
    print("\\nConfusion matrix (rows=true, columns=predicted):\\n", cm)
    print(pd.DataFrame([metrics]).to_string(index=False))
    save_confusion_matrix(cm, ["malignant", "benign"],
                          "Breast Cancer: Confusion Matrix",
                          OUT / "binary_confusion_matrix.png")

    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = metrics["ROC-AUC"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curve — Binary Classification")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "binary_roc_curve.png", dpi=160)
    plt.close(fig)


def multiclass_task():
    df = pd.read_csv(DATA / "iris.csv")
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "One-vs-Rest": make_pipeline(
            StandardScaler(),
            OneVsRestClassifier(LogisticRegression(
                solver="lbfgs", max_iter=5000, random_state=42
            ))
        ),
        "Multinomial (Softmax)": make_pipeline(
            StandardScaler(), make_logistic()
        ),
    }

    rows = []
    target_names = ["setosa", "versicolor", "virginica"]
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            **evaluate(y_test, pred, average="macro")
        })
        cm = confusion_matrix(y_test, pred)
        suffix = "ovr" if name == "One-vs-Rest" else "multinomial"
        save_confusion_matrix(
            cm, target_names, f"Iris: {name} Confusion Matrix",
            OUT / f"iris_confusion_matrix_{suffix}.png"
        )

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "iris_model_comparison.csv", index=False)
    print("\\nMULTICLASS IRIS MODEL COMPARISON")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        binary_task()
        multiclass_task()
    print(f"\\nAll results and plots saved to: {OUT}")
