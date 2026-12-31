import io
import unittest

import numpy as np
import soundfile as sf

from src.predict_emotion import (
    AudioInputError,
    extract_mfcc_features,
    load_wav,
)
from src.feature_extraction import (
    FEATURE_SET,
    extract_advanced_features,
    extract_log_mel_image,
    feature_names,
)


def make_wav(duration: float, sample_rate: int = 16000) -> bytes:
    sample_count = int(duration * sample_rate)
    time = np.arange(sample_count) / sample_rate
    samples = np.column_stack(
        [
            0.3 * np.sin(2 * np.pi * 220 * time),
            0.3 * np.sin(2 * np.pi * 330 * time),
        ]
    )
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    return buffer.getvalue()


class PredictEmotionTests(unittest.TestCase):
    def test_load_wav_converts_stereo_and_resamples(self) -> None:
        signal = load_wav(make_wav(1.0), "speech.wav")

        self.assertEqual(signal.sample_rate, 22050)
        self.assertEqual(signal.samples.ndim, 1)
        self.assertAlmostEqual(signal.duration_seconds, 1.0, places=2)

    def test_rejects_non_wav_and_invalid_audio(self) -> None:
        with self.assertRaisesRegex(AudioInputError, "Unsupported audio format"):
            load_wav(b"audio", "speech.mp3")
        with self.assertRaisesRegex(AudioInputError, "could not be decoded"):
            load_wav(b"not a wav file", "speech.wav")

    def test_rejects_recordings_shorter_than_half_a_second(self) -> None:
        with self.assertRaisesRegex(AudioInputError, "too short"):
            load_wav(make_wav(0.2), "short.wav")

    def test_extracts_the_expected_finite_mfcc_vector(self) -> None:
        signal = load_wav(make_wav(1.0), "speech.wav")
        features = extract_mfcc_features(signal)

        self.assertEqual(features.shape, (26,))
        self.assertTrue(np.isfinite(features).all())

    def test_advanced_features_match_the_named_schema(self) -> None:
        signal = load_wav(make_wav(1.0), "speech.wav")
        features = extract_advanced_features(signal.samples, signal.sample_rate)

        self.assertEqual(features.shape, (len(feature_names(FEATURE_SET)),))
        self.assertEqual(features.shape, (182,))
        self.assertTrue(np.isfinite(features).all())

    def test_cnn_log_mel_input_has_a_fixed_finite_shape(self) -> None:
        signal = load_wav(make_wav(1.0), "speech.wav")
        image = extract_log_mel_image(signal.samples, signal.sample_rate)

        self.assertEqual(image.shape, (64, 256))
        self.assertTrue(np.isfinite(image).all())


if __name__ == "__main__":
    unittest.main()
