from __future__ import annotations

import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from src.cnn_model import SpectrogramCNN
from src.compare_models import save_accuracy_comparison, save_confusion_matrix
from src.feature_extraction import (
    FEATURE_SET,
    extract_advanced_features,
    extract_log_mel_image,
    feature_names,
)
from src.predict_emotion import load_wav


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_CSV = RESULTS_DIR / "ravdess_mfcc_dataset.csv"
FEATURE_CSV = RESULTS_DIR / "ravdess_advanced_features.csv"
MODEL_PATH = MODELS_DIR / "selected_model_advanced.pkl"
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
EMOTION_CODES = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}
RANDOM_STATE = 42
CNN_MAX_EPOCHS = 25
CNN_PATIENCE = 5
CNN_BATCH_SIZE = 64


def collect_audio_records() -> list[dict[str, str]]:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"RAVDESS audio directory not found: {DATASET_DIR}")

    records = []
    for actor_dir in sorted(DATASET_DIR.glob("Actor_*")):
        if not actor_dir.is_dir():
            continue
        for audio_path in sorted(actor_dir.glob("*.wav")):
            fields = audio_path.stem.split("-")
            if len(fields) != 7 or fields[2] not in EMOTION_CODES:
                raise ValueError(f"Unexpected RAVDESS filename: {audio_path.name}")
            actor = actor_dir.name
            if f"Actor_{fields[6]}" != actor:
                raise ValueError(
                    f"Actor folder and filename disagree for {audio_path.name}."
                )
            records.append(
                {
                    "path": str(audio_path),
                    "relative_path": audio_path.relative_to(PROJECT_ROOT).as_posix(),
                    "actor": actor,
                    "emotion": EMOTION_CODES[fields[2]],
                }
            )

    if not records:
        raise ValueError(f"No RAVDESS WAV files found under {DATASET_DIR}.")
    return records


def validate_audio_index(records: list[dict[str, str]]) -> None:
    if not BASELINE_CSV.is_file():
        raise FileNotFoundError(
            f"Baseline feature table not found for dataset validation: {BASELINE_CSV}"
        )
    baseline = pd.read_csv(BASELINE_CSV, usecols=["Actor", "Emotion"])
    expected_counts = Counter(zip(baseline["Actor"], baseline["Emotion"]))
    audio_counts = Counter((record["actor"], record["emotion"]) for record in records)
    if expected_counts != audio_counts:
        raise ValueError(
            "Audio files do not match the actor/emotion counts in the existing "
            "processed dataset."
        )


def load_or_extract_features(
    records: list[dict[str, str]],
) -> tuple[pd.DataFrame, list[str]]:
    columns = feature_names(FEATURE_SET)
    expected_columns = [
        "relative_path",
        "actor",
        "emotion",
        "feature_set",
        *columns,
    ]
    ordered_paths = [record["relative_path"] for record in records]
    expected_paths = set(ordered_paths)

    if FEATURE_CSV.is_file():
        cached = pd.read_csv(FEATURE_CSV)
        cache_valid = (
            list(cached.columns) == expected_columns
            and len(cached) == len(records)
            and cached["relative_path"].is_unique
            and set(cached["relative_path"]) == expected_paths
            and cached["feature_set"].eq(FEATURE_SET).all()
            and not cached[columns].isna().any().any()
            and np.isfinite(cached[columns].to_numpy(dtype=np.float32)).all()
        )
        if cache_valid:
            print(f"Using cached advanced features: {FEATURE_CSV}")
            cached = cached.set_index("relative_path").loc[ordered_paths].copy()
            cached.index.name = "relative_path"
            cached = cached.reset_index()
            return cached, columns

    rows = []
    for index, record in enumerate(records, start=1):
        signal = load_wav(Path(record["path"]).read_bytes(), Path(record["path"]).name)
        values = extract_advanced_features(signal.samples, signal.sample_rate)
        row: dict[str, Any] = {
            "relative_path": record["relative_path"],
            "actor": record["actor"],
            "emotion": record["emotion"],
            "feature_set": FEATURE_SET,
        }
        row.update(zip(columns, values))
        rows.append(row)
        if index % 100 == 0 or index == len(records):
            print(f"Extracted advanced features for {index}/{len(records)} recordings.")

    dataframe = pd.DataFrame(rows, columns=expected_columns)
    if not np.isfinite(dataframe[columns].to_numpy(dtype=np.float32)).all():
        raise ValueError("Advanced feature table contains non-finite values.")
    dataframe.to_csv(FEATURE_CSV, index=False)
    return dataframe, columns


def build_classical_searches(cv: GroupKFold) -> dict[str, GridSearchCV]:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required for this comparison. Install "
            "requirements-advanced.txt and retry."
        ) from exc

    selection = SelectKBest(score_func=f_classif)
    candidates = {
        "SVM (RBF)": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("selection", selection),
                    ("classifier", SVC(class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
            {
                "selection__k": [64, 128, "all"],
                "classifier__C": [1, 10, 50],
                "classifier__gamma": ["scale", 0.01],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("selection", SelectKBest(score_func=f_classif)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=300,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "selection__k": [64, 128, "all"],
                "classifier__max_features": ["sqrt", 0.5],
                "classifier__min_samples_leaf": [1, 2],
            },
        ),
        "Extra Trees": (
            Pipeline(
                [
                    ("selection", SelectKBest(score_func=f_classif)),
                    (
                        "classifier",
                        ExtraTreesClassifier(
                            n_estimators=300,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "selection__k": [64, 128, "all"],
                "classifier__max_features": ["sqrt", 0.5],
                "classifier__min_samples_leaf": [1, 2],
            },
        ),
        "XGBoost": (
            Pipeline(
                [
                    ("selection", SelectKBest(score_func=f_classif)),
                    (
                        "classifier",
                        XGBClassifier(
                            objective="multi:softprob",
                            eval_metric="mlogloss",
                            tree_method="hist",
                            n_estimators=300,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            n_jobs=1,
                            random_state=RANDOM_STATE,
                            verbosity=0,
                        ),
                    ),
                ]
            ),
            {
                "selection__k": [64, 128, "all"],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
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


def load_log_mel_dataset(records: list[dict[str, str]]) -> np.ndarray:
    images = []
    for index, record in enumerate(records, start=1):
        signal = load_wav(Path(record["path"]).read_bytes(), Path(record["path"]).name)
        images.append(extract_log_mel_image(signal.samples, signal.sample_rate))
        if index % 100 == 0 or index == len(records):
            print(f"Prepared CNN spectrograms for {index}/{len(records)} recordings.")
    return np.stack(images)


def train_cnn_fold(
    images: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
) -> tuple[float, int]:
    torch.manual_seed(seed)
    model = SpectrogramCNN(class_count=len(EMOTIONS))
    train_x = torch.from_numpy(images[train_indices]).unsqueeze(1)
    train_y = torch.from_numpy(labels[train_indices]).long()
    validation_x = torch.from_numpy(images[validation_indices]).unsqueeze(1)
    validation_y = torch.from_numpy(labels[validation_indices]).long()

    class_counts = np.bincount(labels[train_indices], minlength=len(EMOTIONS))
    class_weights = len(train_indices) / (
        len(EMOTIONS) * np.maximum(class_counts, 1)
    )
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=CNN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    best_loss = float("inf")
    best_epoch = 1
    patience_remaining = CNN_PATIENCE

    for epoch in range(1, CNN_MAX_EPOCHS + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_function(logits, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_logits = model(validation_x)
            validation_loss = float(
                loss_function(validation_logits, validation_y).item()
            )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.clone() for key, value in model.state_dict().items()
            }
            patience_remaining = CNN_PATIENCE
        else:
            patience_remaining -= 1
            if patience_remaining == 0:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        predictions = model(validation_x).argmax(dim=1).cpu().numpy()
    score = accuracy_score(labels[validation_indices], predictions)
    return float(score), best_epoch


def evaluate_cnn_cv(
    images: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float, list[int], float]:
    fold_scores = []
    best_epochs = []
    started = time.perf_counter()
    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        score, best_epoch = train_cnn_fold(
            images,
            labels,
            train_indices,
            validation_indices,
            RANDOM_STATE + fold_number,
        )
        fold_scores.append(score)
        best_epochs.append(best_epoch)
        print(
            f"CNN actor-aware fold {fold_number}/5: "
            f"accuracy={score:.4f}, best_epoch={best_epoch}"
        )
    return (
        float(np.mean(fold_scores)),
        float(np.std(fold_scores)),
        best_epochs,
        time.perf_counter() - started,
    )


def fit_final_cnn(
    images: np.ndarray,
    labels: np.ndarray,
    training_indices: np.ndarray,
    epochs: int,
) -> SpectrogramCNN:
    torch.manual_seed(RANDOM_STATE)
    model = SpectrogramCNN(class_count=len(EMOTIONS))
    training_x = torch.from_numpy(images[training_indices]).unsqueeze(1)
    training_y = torch.from_numpy(labels[training_indices]).long()
    class_counts = np.bincount(labels[training_indices], minlength=len(EMOTIONS))
    class_weights = len(training_indices) / (
        len(EMOTIONS) * np.maximum(class_counts, 1)
    )
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    loader = DataLoader(
        TensorDataset(training_x, training_y),
        batch_size=CNN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(RANDOM_STATE),
    )

    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def predict_cnn(model: SpectrogramCNN, images: np.ndarray) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(images), CNN_BATCH_SIZE):
            batch = torch.from_numpy(images[start : start + CNN_BATCH_SIZE]).unsqueeze(1)
            predictions.extend(model(batch).argmax(dim=1).cpu().numpy())
    return np.asarray(predictions, dtype=np.int64)


def save_classification_report(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=EMOTIONS,
        output_dict=True,
        zero_division=0,
    )
    report_rows = {emotion: report[emotion] for emotion in EMOTIONS}
    report_rows["accuracy"] = {
        "precision": np.nan,
        "recall": np.nan,
        "f1-score": report["accuracy"],
        "support": len(y_true),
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
    return report


def run_advanced_comparison() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    records = collect_audio_records()
    validate_audio_index(records)
    feature_table, columns = load_or_extract_features(records)
    if len(feature_table) != len(records):
        raise ValueError("Extracted feature rows do not match the audio file count.")

    features = feature_table[columns]
    labels = feature_table["emotion"]
    label_to_index = {emotion: index for index, emotion in enumerate(EMOTIONS)}
    encoded_labels = labels.map(label_to_index).astype(np.int64)
    actors = feature_table["actor"]
    split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(split.split(features, labels, groups=actors))
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train = encoded_labels.iloc[train_indices]
    y_test = labels.iloc[test_indices]
    train_actors = actors.iloc[train_indices]
    test_actors = actors.iloc[test_indices]
    if set(train_actors.unique()) & set(test_actors.unique()):
        raise RuntimeError("Actor leakage detected between training and test partitions.")

    cv = GroupKFold(n_splits=5)
    folds = list(cv.split(x_train, y_train, groups=train_actors))
    searches = build_classical_searches(cv)
    records_for_report: list[dict[str, Any]] = []
    search_results: dict[str, GridSearchCV] = {}
    overall_start = time.perf_counter()

    for name, search in searches.items():
        print(f"Optimizing {name} with grouped cross-validation...")
        started = time.perf_counter()
        search.fit(x_train, y_train, groups=train_actors)
        elapsed = time.perf_counter() - started
        search_results[name] = search
        best_index = search.best_index_
        records_for_report.append(
            {
                "model": name,
                "cv_accuracy_mean": float(search.best_score_),
                "cv_accuracy_std": float(
                    search.cv_results_["std_test_score"][best_index]
                ),
                "search_time_seconds": elapsed,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "selected": False,
                "final_test_accuracy": np.nan,
            }
        )
        print(f"  best grouped-CV accuracy: {search.best_score_:.4f}")

    images = load_log_mel_dataset(records)
    training_images = images[train_indices]
    test_images = images[test_indices]
    training_class_indices = encoded_labels.iloc[train_indices].to_numpy()
    cnn_mean, cnn_std, cnn_epochs, cnn_seconds = evaluate_cnn_cv(
        training_images,
        training_class_indices,
        folds,
    )
    records_for_report.append(
        {
            "model": "CNN (log-Mel)",
            "cv_accuracy_mean": cnn_mean,
            "cv_accuracy_std": cnn_std,
            "search_time_seconds": cnn_seconds,
            "best_params": json.dumps(
                {
                    "epochs_per_fold": cnn_epochs,
                    "architecture": "3-layer Conv2D with dropout and early stopping",
                },
                sort_keys=True,
            ),
            "selected": False,
            "final_test_accuracy": np.nan,
        }
    )

    selected_record = max(
        records_for_report,
        key=lambda record: record["cv_accuracy_mean"],
    )
    selected_name = str(selected_record["model"])
    if selected_name == "CNN (log-Mel)":
        final_epochs = max(1, int(statistics.median(cnn_epochs)))
        selected_model = fit_final_cnn(
            training_images,
            training_class_indices,
            np.arange(len(training_class_indices)),
            final_epochs,
        )
        predictions = predict_cnn(selected_model, test_images)
        y_pred = np.asarray([EMOTIONS[index] for index in predictions])
        model_type = "cnn"
        artifact: dict[str, Any] = {
            "model_type": model_type,
            "model_name": selected_name,
            "feature_set": "logmel_cnn_v1",
            "feature_columns": [],
            "class_names": EMOTIONS,
            "cnn_state_dict": {
                key: value.cpu() for key, value in selected_model.state_dict().items()
            },
            "final_epochs": final_epochs,
            "confidence_label": "Uncalibrated model score",
        }
    else:
        selected_model = search_results[selected_name].best_estimator_
        predictions = selected_model.predict(x_test)
        y_pred = np.asarray([EMOTIONS[int(index)] for index in predictions])
        model_type = "sklearn"
        artifact = {
            "model_type": model_type,
            "estimator": selected_model,
            "model_name": selected_name,
            "feature_set": FEATURE_SET,
            "feature_columns": columns,
            "class_names": EMOTIONS,
            "confidence_label": "Uncalibrated model score",
        }

    final_test_accuracy = accuracy_score(y_test, y_pred)
    selected_record["selected"] = True
    selected_record["final_test_accuracy"] = float(final_test_accuracy)
    comparison = pd.DataFrame(records_for_report).sort_values(
        "cv_accuracy_mean",
        ascending=False,
    )
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    report = save_classification_report(y_test, y_pred)
    save_confusion_matrix(y_test, y_pred)
    save_accuracy_comparison(comparison)
    total_search_seconds = time.perf_counter() - overall_start

    artifact.update(
        {
            "validation_accuracy_mean": float(selected_record["cv_accuracy_mean"]),
            "validation_accuracy_std": float(selected_record["cv_accuracy_std"]),
            "test_accuracy": float(final_test_accuracy),
            "test_actors": sorted(test_actors.unique()),
            "training_actors": sorted(train_actors.unique()),
            "feature_version": FEATURE_SET,
        }
    )
    joblib.dump(artifact, MODEL_PATH)

    summary = (
        "Advanced Speech Emotion Recognition Model Comparison\n"
        "=====================================================\n"
        f"Dataset rows: {len(features)}\n"
        f"Advanced feature count: {len(columns)}\n"
        "Advanced features: MFCC mean/std, delta and delta-delta, spectral contrast,\n"
        "centroid, bandwidth, rolloff, RMS, zero-crossing rate, and log-Mel statistics.\n"
        f"Training rows: {len(train_indices)}\n"
        f"Test rows: {len(test_indices)}\n"
        f"Training actors: {', '.join(sorted(train_actors.unique()))}\n"
        f"Test actors: {', '.join(sorted(test_actors.unique()))}\n"
        "Validation: 5-fold GroupKFold by actor on training actors only.\n"
        f"Selected model: {selected_name}\n"
        f"Selected-model mean CV accuracy: {selected_record['cv_accuracy_mean']:.4f}\n"
        f"Selected-model final test accuracy: {final_test_accuracy:.4f}\n"
        f"Test macro F1: {report['macro avg']['f1-score']:.4f}\n"
        f"Test weighted F1: {report['weighted avg']['f1-score']:.4f}\n"
        f"Total search and training time (seconds): {total_search_seconds:.2f}\n"
        "\nThe held-out actors were excluded from feature selection, hyperparameter\n"
        "selection, CNN early stopping, and final model fitting. The final test set\n"
        "was scored once after selecting by grouped cross-validation.\n"
    )
    (RESULTS_DIR / "evaluation_summary.txt").write_text(summary, encoding="utf-8")
    print(f"\nSelected model: {selected_name}")
    print(f"Grouped CV accuracy: {selected_record['cv_accuracy_mean']:.4f}")
    print(f"Actor-held-out test accuracy: {final_test_accuracy:.4f}")
    print(f"Advanced model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    run_advanced_comparison()
