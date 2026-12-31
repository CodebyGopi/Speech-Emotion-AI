from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, Protocol, TypedDict, cast

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.base import BaseEstimator

from src.feature_extraction import (
    extract_features,
    extract_log_mel_image,
    feature_names,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADVANCED_MODEL_PATH = PROJECT_ROOT / "models" / "selected_model_advanced.pkl"
MODEL_PATH = (
    ADVANCED_MODEL_PATH
    if ADVANCED_MODEL_PATH.is_file()
    else PROJECT_ROOT / "models" / "selected_model_candidate.pkl"
)
TARGET_SAMPLE_RATE = 22050
MIN_AUDIO_SECONDS = 0.5
N_MFCC = 13


class AudioInputError(ValueError):
    """Raised when an uploaded recording is invalid or cannot be decoded."""


class ModelArtifactError(RuntimeError):
    """Raised when the saved model bundle is missing required inference metadata."""


class EmotionEstimator(Protocol):
    def predict(self, features: pd.DataFrame) -> np.ndarray: ...


class ModelBundle(TypedDict):
    model_type: str
    estimator: NotRequired[EmotionEstimator | None]
    inference_model: NotRequired[Any]
    model_name: str
    feature_columns: list[str]
    feature_set: str
    validation_accuracy_mean: float
    test_accuracy: float
    test_actors: list[str]
    class_names: list[str]
    confidence_label: str


class PredictionResult(TypedDict):
    emotion: str
    confidence: float | None
    confidence_label: str
    model_name: str
    explanation: str


@dataclass(frozen=True)
class AudioSignal:
    samples: np.ndarray
    sample_rate: int
    filename: str

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate


def load_model_bundle(path: Path = MODEL_PATH) -> ModelBundle:
    if not path.is_file():
        raise FileNotFoundError(f"Selected model artifact not found: {path}")

    saved_object = joblib.load(path)
    if not isinstance(saved_object, dict):
        raise ModelArtifactError("Saved model artifact is not a model bundle.")

    required_fields = {
        "model_name",
        "feature_columns",
        "feature_set",
        "validation_accuracy_mean",
        "test_accuracy",
        "test_actors",
    }
    missing_fields = required_fields - set(saved_object)
    if missing_fields:
        raise ModelArtifactError(
            f"Saved model bundle is missing fields: {sorted(missing_fields)}"
        )

    model_type = saved_object.get("model_type", "sklearn")
    feature_set = saved_object["feature_set"]
    feature_columns = saved_object["feature_columns"]
    saved_object.setdefault("class_names", [
        "Neutral",
        "Calm",
        "Happy",
        "Sad",
        "Angry",
        "Fearful",
        "Disgust",
        "Surprised",
    ])
    saved_object.setdefault("confidence_label", "Uncalibrated model score")
    class_names = saved_object["class_names"]
    if not isinstance(class_names, list) or len(class_names) != 8:
        raise ModelArtifactError("Saved model bundle must contain eight class names.")

    if model_type == "sklearn":
        estimator = saved_object.get("estimator")
        if not isinstance(estimator, BaseEstimator) or not callable(
            getattr(estimator, "predict", None)
        ):
            raise ModelArtifactError("Saved model bundle does not contain a classifier.")
        try:
            expected_columns = feature_names(feature_set)
        except ValueError as exc:
            raise ModelArtifactError(str(exc)) from exc
        if feature_columns != expected_columns:
            raise ModelArtifactError(
                "Saved feature columns do not match the selected feature extractor."
            )
    elif model_type == "cnn":
        if feature_set != "logmel_cnn_v1" or feature_columns != []:
            raise ModelArtifactError("CNN model metadata is inconsistent.")
        if "cnn_state_dict" not in saved_object:
            raise ModelArtifactError("Saved CNN model weights are missing.")
        import torch

        from src.cnn_model import SpectrogramCNN

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        inference_model = SpectrogramCNN(
            class_count=len(class_names)
        )
        inference_model.load_state_dict(saved_object["cnn_state_dict"])
        inference_model.eval()
        saved_object["inference_model"] = inference_model
    else:
        raise ModelArtifactError(f"Unknown saved model type: {model_type}")

    saved_object["model_type"] = model_type
    return cast(ModelBundle, saved_object)


def load_wav(data: bytes, filename: str) -> AudioSignal:
    if Path(filename).suffix.lower() != ".wav":
        raise AudioInputError("Unsupported audio format. Please upload a WAV file.")
    if not data:
        raise AudioInputError("The uploaded WAV file is empty.")

    try:
        with sf.SoundFile(io.BytesIO(data)) as audio_file:
            if audio_file.format != "WAV":
                raise AudioInputError(
                    "The uploaded file is not a supported WAV audio recording."
                )
            source_rate = audio_file.samplerate
            audio = audio_file.read(dtype="float32", always_2d=True)
    except AudioInputError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioInputError(
            "The WAV file could not be decoded. Please check that it is a valid audio file."
        ) from exc

    if audio.size == 0 or source_rate <= 0:
        raise AudioInputError("The uploaded WAV file contains no audio samples.")

    mono_audio = audio.mean(axis=1)
    if not np.isfinite(mono_audio).all():
        raise AudioInputError("The audio contains invalid numeric samples.")

    duration = len(mono_audio) / source_rate
    if duration < MIN_AUDIO_SECONDS:
        raise AudioInputError(
            f"Audio is too short ({duration:.2f}s). Please upload at least "
            f"{MIN_AUDIO_SECONDS:.1f} seconds of audio."
        )

    if source_rate != TARGET_SAMPLE_RATE:
        mono_audio = librosa.resample(
            mono_audio, orig_sr=source_rate, target_sr=TARGET_SAMPLE_RATE
        )

    if not len(mono_audio):
        raise AudioInputError("No audio samples remain after resampling.")
    return AudioSignal(
        samples=np.asarray(mono_audio, dtype=np.float32),
        sample_rate=TARGET_SAMPLE_RATE,
        filename=Path(filename).name,
    )


def extract_mfcc_features(signal: AudioSignal) -> np.ndarray:
    features = extract_features(
        signal.samples,
        signal.sample_rate,
        "existing_mfcc26",
    )
    if features.shape != (26,) or not np.isfinite(features).all():
        raise AudioInputError("Could not extract a complete MFCC feature vector.")
    return features


def predict_emotion(signal: AudioSignal, bundle: ModelBundle) -> PredictionResult:
    confidence: float | None = None
    if bundle["model_type"] == "cnn":
        import torch

        inference_model = bundle.get("inference_model")
        if inference_model is None:
            raise ModelArtifactError("The saved CNN was not initialized for inference.")
        image = extract_log_mel_image(signal.samples, signal.sample_rate)
        image_tensor = torch.from_numpy(image[None, None, ...])
        with torch.inference_mode():
            probabilities = torch.softmax(inference_model(image_tensor), dim=1)[0]
        class_index = int(torch.argmax(probabilities).item())
        emotion = bundle["class_names"][class_index]
        confidence = float(probabilities[class_index].item())
    else:
        values = extract_features(
            signal.samples,
            signal.sample_rate,
            bundle["feature_set"],
        )
        feature_row = pd.DataFrame(
            [values],
            columns=bundle["feature_columns"],
        )
        estimator = bundle.get("estimator")
        if estimator is None:
            raise ModelArtifactError("The saved classifier is missing.")
        prediction = estimator.predict(feature_row)
        if len(prediction) != 1:
            raise RuntimeError("The selected model returned an invalid prediction.")

        raw_emotion = prediction[0]
        if isinstance(raw_emotion, (int, np.integer)):
            emotion = bundle["class_names"][int(raw_emotion)]
        else:
            emotion = str(raw_emotion)
        predict_proba = getattr(estimator, "predict_proba", None)
        if callable(predict_proba):
            probabilities = np.asarray(predict_proba(feature_row))[0]
            if probabilities.size:
                model_classes = getattr(estimator, "classes_", None)
                matching_classes = (
                    np.flatnonzero(np.asarray(model_classes) == raw_emotion)
                    if model_classes is not None
                    else np.asarray([], dtype=int)
                )
                confidence = float(
                    probabilities[matching_classes[0]]
                    if matching_classes.size
                    else np.max(probabilities)
                )

    return {
        "emotion": emotion,
        "confidence": confidence,
        "confidence_label": (
            bundle["confidence_label"]
            if confidence is not None
            else "Not available"
        ),
        "model_name": bundle["model_name"],
        "explanation": (
            f"The model matched this recording's acoustic feature pattern to "
            f"{emotion}. This is a model prediction, not a verified psychological "
            "assessment."
        ),
    }


def predict_segments(
    signal: AudioSignal,
    bundle: ModelBundle,
    window_seconds: float = 2.5,
    overlap_seconds: float = 1.0,
) -> pd.DataFrame:
    if window_seconds <= 0:
        raise ValueError("The segment window must be greater than zero.")
    if overlap_seconds < 0 or overlap_seconds >= window_seconds:
        raise ValueError("Overlap must be non-negative and smaller than the window.")

    window_samples = max(1, int(window_seconds * signal.sample_rate))
    step_samples = max(1, int((window_seconds - overlap_seconds) * signal.sample_rate))
    rows = []
    start_sample = 0
    segment_number = 1

    while start_sample < len(signal.samples):
        end_sample = min(start_sample + window_samples, len(signal.samples))
        segment = AudioSignal(
            samples=signal.samples[start_sample:end_sample],
            sample_rate=signal.sample_rate,
            filename=signal.filename,
        )
        result = predict_emotion(segment, bundle)
        rows.append(
            {
                "segment": segment_number,
                "start_time": start_sample / signal.sample_rate,
                "end_time": end_sample / signal.sample_rate,
                "emotion": result["emotion"],
                "confidence": result["confidence"],
            }
        )
        if end_sample == len(signal.samples):
            break
        start_sample += step_samples
        segment_number += 1

    return pd.DataFrame(rows)


def extract_acoustic_series(
    signal: AudioSignal,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    hop_length = 512
    features = {
        "RMS energy": librosa.feature.rms(
            y=signal.samples, frame_length=2048, hop_length=hop_length
        )[0],
        "Zero-crossing rate": librosa.feature.zero_crossing_rate(
            signal.samples, frame_length=2048, hop_length=hop_length
        )[0],
        "Spectral centroid (Hz)": librosa.feature.spectral_centroid(
            y=signal.samples, sr=signal.sample_rate, hop_length=hop_length
        )[0],
    }
    series = {}
    for name, values in features.items():
        times = librosa.frames_to_time(
            np.arange(len(values)),
            sr=signal.sample_rate,
            hop_length=hop_length,
        )
        series[name] = (times, values)
    return series
