from __future__ import annotations

import librosa
import numpy as np


FEATURE_SET = "advanced_acoustic_v1"
TARGET_SAMPLE_RATE = 22050
N_MFCC = 13
N_MELS = 40
MEL_IMAGE_BANDS = 64
MEL_IMAGE_FRAMES = 256
N_FFT = 2048
HOP_LENGTH = 512

FEATURE_GROUPS = (
    ("mfcc", 13),
    ("mfcc_delta", 13),
    ("mfcc_delta2", 13),
    ("contrast", 7),
    ("centroid", 1),
    ("bandwidth", 1),
    ("rolloff", 1),
    ("rms", 1),
    ("zcr", 1),
    ("mel", N_MELS),
)


def feature_names(feature_set: str) -> list[str]:
    if feature_set == "existing_mfcc26":
        return [f"MFCC_{index}" for index in range(1, 27)]
    if feature_set != FEATURE_SET:
        raise ValueError(f"Unsupported feature set: {feature_set}")

    return [
        f"{group}_{statistic}_{index:02d}"
        for group, width in FEATURE_GROUPS
        for statistic in ("mean", "std")
        for index in range(1, width + 1)
    ]


def extract_advanced_features(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=samples,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    mel_power = librosa.feature.melspectrogram(
        y=samples,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max)

    feature_matrices = (
        ("mfcc", mfcc),
        ("mfcc_delta", librosa.feature.delta(mfcc, order=1)),
        ("mfcc_delta2", librosa.feature.delta(mfcc, order=2)),
        (
            "contrast",
            librosa.feature.spectral_contrast(
                y=samples,
                sr=sample_rate,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
            ),
        ),
        (
            "centroid",
            librosa.feature.spectral_centroid(
                y=samples,
                sr=sample_rate,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
            ),
        ),
        (
            "bandwidth",
            librosa.feature.spectral_bandwidth(
                y=samples,
                sr=sample_rate,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
            ),
        ),
        (
            "rolloff",
            librosa.feature.spectral_rolloff(
                y=samples,
                sr=sample_rate,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
            ),
        ),
        (
            "rms",
            librosa.feature.rms(
                y=samples,
                frame_length=N_FFT,
                hop_length=HOP_LENGTH,
            ),
        ),
        (
            "zcr",
            librosa.feature.zero_crossing_rate(
                samples,
                frame_length=N_FFT,
                hop_length=HOP_LENGTH,
            ),
        ),
        ("mel", mel_db),
    )

    feature_values = []
    for _, matrix in feature_matrices:
        feature_values.extend(np.mean(matrix, axis=1))
        feature_values.extend(np.std(matrix, axis=1))

    result = np.asarray(feature_values, dtype=np.float32)
    expected_width = len(feature_names(FEATURE_SET))
    if result.shape != (expected_width,) or not np.isfinite(result).all():
        raise ValueError("Advanced audio feature extraction produced invalid values.")
    return result


def extract_features(
    samples: np.ndarray,
    sample_rate: int,
    feature_set: str,
) -> np.ndarray:
    if feature_set == FEATURE_SET:
        return extract_advanced_features(samples, sample_rate)
    if feature_set == "existing_mfcc26":
        mfcc = librosa.feature.mfcc(
            y=samples,
            sr=sample_rate,
            n_mfcc=N_MFCC,
        )
        return np.concatenate(
            [np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]
        ).astype(np.float32)
    raise ValueError(f"Unsupported feature set: {feature_set}")


def extract_log_mel_image(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    mel_power = librosa.feature.melspectrogram(
        y=samples,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=MEL_IMAGE_BANDS,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max)
    mel_db = np.clip(mel_db, -80.0, 0.0)
    mel_db = librosa.util.fix_length(
        mel_db,
        size=MEL_IMAGE_FRAMES,
        axis=1,
    )
    return ((mel_db + 40.0) / 40.0).astype(np.float32)
