"""
CPU5006 – Assessment S2
Machine Learning Scientific Research Paper
(With Confusion Matrix + ROC-AUC Visualization)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income"
]


def load_data(data_dir: Path) -> pd.DataFrame:
    train = pd.read_csv(data_dir / "adult.data", names=COLUMNS, skipinitialspace=True)
    test = pd.read_csv(
        data_dir / "adult.test",
        names=COLUMNS,
        skipinitialspace=True,
        comment="|"
    )
    df = pd.concat([train, test], ignore_index=True)
    df["income"] = df["income"].astype(str).str.strip().str.replace(".", "", regex=False)
    df.replace("?", np.nan, inplace=True)

    # Keep only valid labels, then drop missing
    df = df[df["income"].isin(["<=50K", ">50K"])].dropna().reset_index(drop=True)
    return df


def plot_confusion_matrix(cm: np.ndarray, labels, title: str, save_path: Path) -> None:
    fig = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=0)
    plt.yticks(tick_marks, labels)

    # Write numbers inside boxes
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--show-plots", action="store_true", help="Show plots on screen")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_dir)

    X = df.drop("income", axis=1)
    y = df["income"].astype(str)

    # Convert labels to 0/1 for ROC-AUC (positive class = >50K)
    y_bin = (y == ">50K").astype(int).values

    cat_cols = X.select_dtypes(include="object").columns
    num_cols = X.select_dtypes(exclude="object").columns

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

    X_train, X_test, y_train, y_test, y_train_bin, y_test_bin = train_test_split(
        X, y, y_bin,
        test_size=0.2,
        random_state=42,
        stratify=y_bin
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    results = {}

    # ROC plot (both models on same graph)
    fig_roc = plt.figure()
    plt.title("ROC Curve - Adult Income (>50K as positive)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    for name, model in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", model)
        ])

        pipe.fit(X_train, y_train)

        # Predictions
        preds = pipe.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, preds)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="binary", pos_label=">50K", zero_division=0
        )

        # Confusion Matrix
        labels = ["<=50K", ">50K"]
        cm = confusion_matrix(y_test, preds, labels=labels)
        cm_path = out_dir / f"confusion_matrix_{name}.png"
        plot_confusion_matrix(cm, labels, f"Confusion Matrix - {name}", cm_path)

        # ROC-AUC (use probability of positive class)
        # Works for both Logistic Regression and Random Forest (both support predict_proba)
        proba_pos = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test_bin, proba_pos)
        fpr, tpr, _ = roc_curve(y_test_bin, proba_pos)

        # Plot ROC line for this model
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

        # Save results for JSON
        results[name] = {
            "accuracy": float(acc),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "roc_auc": float(auc),
            "confusion_matrix_png": str(cm_path)
        }

    # Add diagonal line in ROC
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
    plt.legend(loc="lower right")

    roc_path = out_dir / "roc_curve.png"
    fig_roc.savefig(roc_path, dpi=200, bbox_inches="tight")
    plt.close(fig_roc)

    # Save metrics JSON
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("DONE ✅")
    print("Saved metrics:", metrics_path)
    print("Saved ROC curve:", roc_path)
    print("Saved Confusion Matrices:")
    for name in models.keys():
        print(" -", out_dir / f"confusion_matrix_{name}.png")

    # Optional: show plots on screen
    if args.show_plots:
        # Show ROC
        img = plt.imread(roc_path)
        plt.figure()
        plt.imshow(img)
        plt.axis("off")
        plt.title("ROC Curve")
        plt.show()

        # Show confusion matrices
        for name in models.keys():
            cm_img = plt.imread(out_dir / f"confusion_matrix_{name}.png")
            plt.figure()
            plt.imshow(cm_img)
            plt.axis("off")
            plt.title(f"Confusion Matrix - {name}")
            plt.show()


if __name__ == "__main__":
    main()
