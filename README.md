# Speech Emotion Recognition System

A research prototype for classifying speech recordings into eight RAVDESS
emotion categories. It extracts advanced Librosa acoustic features, compares
traditional classifiers and a log-Mel CNN using actor-aware validation, and
provides a public-facing Streamlit app for audio analysis.

This is an acoustic-pattern classifier, not a clinical or psychological
assessment.

## Problem and objectives

Speech contains acoustic characteristics that can be used to model the emotion
labels assigned to recordings. This project aims to:

- Extract consistent MFCC, delta, spectral, and log-Mel features.
- Compare SVM, Random Forest, Extra Trees, XGBoost, and CNN models without mixing speakers
  between training and validation folds.
- Report performance on an actor-held-out test partition.
- Explore WAV recordings with prediction, segment-wise tracking, and acoustic
  visualizations.

## Dataset

The project uses the RAVDESS Audio Speech Dataset. The local dataset is expected
under `dataset/Actor_01/` through `dataset/Actor_24/`. The supplied processed
feature table contains 1,440 recordings, 24 actors, eight labels, and no missing
values.

RAVDESS labels apply to complete recordings. Segment predictions in this app are
not verified labels for individual time windows.

## Technologies

- Python 3.13
- Librosa, NumPy, pandas, SoundFile
- scikit-learn, XGBoost, PyTorch, and Joblib
- Streamlit and Plotly
- SQLite for prediction metadata

## Project layout

```text
Emotion/
├── app.py
├── dataset/
│   └── Actor_01/ ... Actor_24/
├── models/
│   ├── svm_emotion_model.pkl
│   ├── selected_model_candidate.pkl
│   └── selected_model_advanced.pkl
├── results/
│   ├── ravdess_mfcc_dataset.csv
│   ├── ravdess_advanced_features.csv
│   ├── model_comparison.csv
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   ├── accuracy_comparison.png
│   └── evaluation_summary.txt
├── src/
│   ├── cnn_model.py
│   ├── check_dataset.py
│   ├── compare_models.py
│   ├── feature_extraction.py
│   ├── predict_emotion.py
│   ├── prediction_history.py
│   ├── preprocessing.py
│   ├── train_advanced_models.py
│   └── train_model.py
├── tests/
│   ├── test_predict_emotion.py
│   └── test_prediction_history.py
├── requirements.txt
└── requirements-advanced.txt
```

Prediction history is created at `results/prediction_history.sqlite3` when the
first prediction is saved. Uploaded audio is not stored.

## Feature extraction and training

The advanced pipeline extracts 182 summary features: MFCC means and standard
deviations, first- and second-order MFCC deltas, spectral contrast, centroid,
bandwidth, rolloff, RMS energy, zero-crossing rate, and log-Mel band statistics.
A separate 64-band log-Mel representation is used by the CNN. Training and
uploaded-audio inference call the same feature extraction functions.

`src/train_advanced_models.py` reserves the fixed 20% actor-grouped test set,
then uses five-fold `GroupKFold` on training actors. Feature selection is
inside each scikit-learn pipeline, so selectors are fit only on each fold's
training rows. The CNN uses those actor folds, class-weighted loss, dropout,
and validation-fold early stopping. Its final epoch count is set from the
median best epoch across validation folds, then it is fit on training actors.
The held-out test set is not used for feature selection, hyperparameter
selection, CNN stopping, or fitting.

`src/compare_models.py` remains the earlier 26-feature baseline comparison;
the advanced pipeline writes a separately named model artifact.

## Measured model performance

Advanced feature and model-comparison results will be written to
`results/model_comparison.csv`, `results/classification_report.csv`,
`results/confusion_matrix.png`, and `results/evaluation_summary.txt` by the
training command below. The report distinguishes actor-grouped CV from the
selected model's final held-out test score. It reports measured performance
only; the 75% goal is not assumed or forced.

## Installation

Open PowerShell in the project directory. If the existing `.venv` is present,
activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

For a new environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the additional CPU XGBoost and PyTorch packages to run the full
comparison, including the CNN:

```powershell
python -m pip install -r requirements-advanced.txt
```

The processed CSV at `results/ravdess_mfcc_dataset.csv` and the RAVDESS audio
folders are both required for the advanced comparison.

## Run model comparison

From the project root:

```powershell
python -m src.train_advanced_models
```

The first run extracts and caches the advanced features in
`results/ravdess_advanced_features.csv`; later runs reuse that table after
validating its feature version and audio-file index. The comparison writes
evaluation reports and charts to `results/` and saves the selected model as
`models/selected_model_advanced.pkl`. The older trainer and model artifacts are
not overwritten.

The app loads the advanced artifact when present, otherwise it falls back to
the earlier candidate. It does not retrain at startup.

## Run the application

```powershell
python -m streamlit run .\app.py
```

The app provides a responsive six-page interface:

- **Home:** product introduction, eight emotion categories, and a short guide.
- **Emotion Detection:** WAV upload (up to 25 MB), playback, prediction,
  confidence estimate, waveform, and spectrogram.
- **Emotion Timeline:** overlapping 2.5-second windows with timestamps,
  per-segment predictions, confidence estimates, and an interactive chart.
- **Model Performance:** held-out test metrics, actor-grouped CV comparison,
  per-emotion recall, classification report, and confusion matrix.
- **History:** locally stored prediction metadata and confidence estimate type.
- **About:** purpose, dataset, supported emotions, methodology, and limitations.

Uncalibrated confidence estimates are labeled as model scores. Models that do
not support an estimate display it as unavailable. Additional acoustic plots
are available in an expander on the prediction page. Uploaded audio is not
retained in prediction history.

## Tests

Run the focused audio-input and MFCC tests with:

```powershell
python -m unittest discover -s .\tests -v
```

## Limitations and future work

- RAVDESS is acted speech and is not a clinically validated measure of emotion.
- Performance on unseen actors may remain below the 75% target and varies by
  emotion.
- Segment-wise outputs are acoustic predictions, not verified emotion changes.
- Confidence estimates are not calibrated probabilities.
- Future work should add speakers and spontaneous speech, and explore
  group-aware calibration and augmentation using the same actor-independent
  evaluation principle.
