from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "results" / "ravdess_mfcc_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
EMOTIONS = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Disgust",
    "Surprised",
]
RANDOM_STATE = 42


def load_dataset() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Processed feature dataset not found: {DATASET_PATH}")

    dataframe = pd.read_csv(DATASET_PATH)
    required_columns = {"Emotion", "Actor"}
    missing_columns = required_columns - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    feature_columns = [
        column for column in dataframe.columns if column not in required_columns
    ]
    if not feature_columns:
        raise ValueError("Dataset contains no acoustic feature columns.")
    if not all(pd.api.types.is_numeric_dtype(dataframe[column]) for column in feature_columns):
        raise ValueError("All acoustic feature columns must be numeric.")
    if dataframe[feature_columns + ["Emotion", "Actor"]].isna().any().any():
        raise ValueError("Dataset contains missing feature, emotion, or actor values.")
    unknown_emotions = set(dataframe["Emotion"].unique()) - set(EMOTIONS)
    if unknown_emotions:
        raise ValueError(f"Dataset contains unknown emotion labels: {sorted(unknown_emotions)}")

    return dataframe[feature_columns], dataframe["Emotion"], dataframe["Actor"]


def build_searches(cv: GroupKFold) -> dict[str, GridSearchCV]:
    candidates = {
        "SVM (RBF)": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(kernel="rbf", random_state=RANDOM_STATE)),
                ]
            ),
            {
                "classifier__C": [1, 10],
                "classifier__gamma": ["scale", 0.01],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=250, random_state=RANDOM_STATE, n_jobs=1
            ),
            {
                "max_features": ["sqrt", 0.75],
                "min_samples_leaf": [1, 2],
            },
        ),
        "Extra Trees": (
            ExtraTreesClassifier(
                n_estimators=250, random_state=RANDOM_STATE, n_jobs=1
            ),
            {
                "max_features": ["sqrt", 0.75],
                "min_samples_leaf": [1, 2],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(
                n_estimators=150, random_state=RANDOM_STATE
            ),
            {
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=150, random_state=RANDOM_STATE
            ),
            {
                "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [15, 31],
            },
        ),
    }

    return {
        name: GridSearchCV(
            estimator=estimator,
            param_grid=parameter_grid,
            scoring="accuracy",
            cv=cv,
            n_jobs=-1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        for name, (estimator, parameter_grid) in candidates.items()
    }


def save_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=EMOTIONS)
    pd.DataFrame(matrix, index=EMOTIONS, columns=EMOTIONS).to_csv(
        RESULTS_DIR / "confusion_matrix.csv", index_label="Actual"
    )

    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Recordings")
    axis.set(
        xticks=np.arange(len(EMOTIONS)),
        yticks=np.arange(len(EMOTIONS)),
        xticklabels=EMOTIONS,
        yticklabels=EMOTIONS,
        xlabel="Predicted emotion",
        ylabel="Actual emotion",
        title="Confusion Matrix — Actor-Held-Out Test Set",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(figure)


def save_accuracy_comparison(comparison: pd.DataFrame) -> None:
    ordered = comparison.sort_values("cv_accuracy_mean")
    figure, axis = plt.subplots(figsize=(10, 6))
    bars = axis.barh(
        ordered["model"],
        ordered["cv_accuracy_mean"],
        xerr=ordered["cv_accuracy_std"],
        color="#8bbf9f",
        capsize=3,
    )
    for bar, row in zip(bars, ordered.itertuples()):
        if row.selected:
            axis.scatter(
                row.final_test_accuracy,
                bar.get_y() + bar.get_height() / 2,
                marker="D",
                color="#c77936",
                zorder=3,
                label="Selected model: final test",
            )
    axis.set(
        xlabel="Accuracy",
        xlim=(0, 1),
        title="Grouped Cross-Validation Accuracy (test score shown for selected model only)",
    )
    axis.grid(axis="x", alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(handles[:1], labels[:1], loc="lower right")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "accuracy_comparison.png", dpi=180)
    plt.close(figure)


def run_comparison() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    features, labels, actors = load_dataset()

    split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    train_indices, test_indices = next(split.split(features, labels, groups=actors))
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = labels.iloc[train_indices], labels.iloc[test_indices]
    train_actors = actors.iloc[train_indices]
    test_actors = actors.iloc[test_indices]

    if set(train_actors.unique()) & set(test_actors.unique()):
        raise RuntimeError("Actor leakage detected between training and test partitions.")
    if len(set(train_actors.unique())) < 5:
        raise ValueError("At least five training actors are required for GroupKFold.")

    cv = GroupKFold(n_splits=5)
    searches = build_searches(cv)
    records = []
    overall_start = time.perf_counter()

    for name, search in searches.items():
        print(f"Evaluating {name} with actor-aware cross-validation...")
        started = time.perf_counter()
        search.fit(x_train, y_train, groups=train_actors)
        search_seconds = time.perf_counter() - started
        best_index = search.best_index_
        records.append(
            {
                "model": name,
                "cv_accuracy_mean": search.best_score_,
                "cv_accuracy_std": search.cv_results_["std_test_score"][best_index],
                "search_time_seconds": search_seconds,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "selected": False,
                "final_test_accuracy": np.nan,
            }
        )
        print(
            f"  best grouped-CV accuracy: {search.best_score_:.4f} "
            f"(search {search_seconds:.1f}s)"
        )

    best_name = max(
        searches,
        key=lambda name: searches[name].best_score_,
    )
    best_search = searches[best_name]
    selected_model = best_search.best_estimator_
    predictions = selected_model.predict(x_test)
    final_test_accuracy = accuracy_score(y_test, predictions)
    total_search_seconds = time.perf_counter() - overall_start

    for record in records:
        if record["model"] == best_name:
            record["selected"] = True
            record["final_test_accuracy"] = final_test_accuracy

    comparison = pd.DataFrame(records).sort_values(
        "cv_accuracy_mean", ascending=False
    )
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    report = classification_report(
        y_test,
        predictions,
        labels=EMOTIONS,
        output_dict=True,
        zero_division=0,
    )
    report_rows = {emotion: report[emotion] for emotion in EMOTIONS}
    report_rows["accuracy"] = {
        "precision": np.nan,
        "recall": np.nan,
        "f1-score": report["accuracy"],
        "support": len(y_test),
    }
    report_rows["macro avg"] = report["macro avg"]
    report_rows["weighted avg"] = report["weighted avg"]
    report_frame = pd.DataFrame.from_dict(report_rows, orient="index")
    report_frame.index.name = "class_or_average"
    report_frame["per_emotion_accuracy"] = [
        report[row]["recall"] if row in EMOTIONS else np.nan
        for row in report_frame.index
    ]
    report_frame.to_csv(RESULTS_DIR / "classification_report.csv")

    save_confusion_matrix(y_test, predictions)
    save_accuracy_comparison(comparison)

    summary = (
        "Speech Emotion Recognition — Stage 1 Model Comparison\n"
        "=======================================================\n"
        f"Dataset rows: {len(features)}\n"
        f"Feature count: {features.shape[1]}\n"
        f"Training rows: {len(train_indices)}\n"
        f"Test rows: {len(test_indices)}\n"
        f"Training actors: {', '.join(sorted(train_actors.unique()))}\n"
        f"Test actors: {', '.join(sorted(test_actors.unique()))}\n"
        "Validation: 5-fold GroupKFold, grouped by actor, on training actors only\n"
        f"Selected model: {best_name}\n"
        f"Selected-model mean CV accuracy: {best_search.best_score_:.4f}\n"
        f"Selected-model final test accuracy: {final_test_accuracy:.4f}\n"
        f"Selected-model test macro F1: {report['macro avg']['f1-score']:.4f}\n"
        f"Selected-model test weighted F1: {report['weighted avg']['f1-score']:.4f}\n"
        f"Total model-search time (seconds): {total_search_seconds:.2f}\n"
        "\nThe final test set was not used for model selection or hyperparameter tuning.\n"
        "The comparison chart shows grouped-CV results for all candidates and the\n"
        "final test accuracy only for the selected model.\n"
    )
    (RESULTS_DIR / "evaluation_summary.txt").write_text(
        summary, encoding="utf-8"
    )

    candidate_path = MODELS_DIR / "selected_model_candidate.pkl"
    joblib.dump(
        {
            "estimator": selected_model,
            "model_name": best_name,
            "feature_columns": list(features.columns),
            "feature_set": "existing_mfcc26",
            "validation_accuracy_mean": float(best_search.best_score_),
            "test_accuracy": float(final_test_accuracy),
            "test_actors": sorted(test_actors.unique()),
        },
        candidate_path,
    )

    print(f"\nSelected model: {best_name}")
    print(f"Grouped CV accuracy: {best_search.best_score_:.4f}")
    print(f"Actor-held-out test accuracy: {final_test_accuracy:.4f}")
    print(f"Reports saved to: {RESULTS_DIR}")
    print(f"Candidate model saved to: {candidate_path}")


if __name__ == "__main__":
    run_comparison()
