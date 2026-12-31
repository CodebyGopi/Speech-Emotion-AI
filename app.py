from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.predict_emotion import (
    AudioInputError,
    AudioSignal,
    ModelArtifactError,
    ModelBundle,
    extract_acoustic_series,
    load_model_bundle,
    load_wav,
    predict_emotion,
    predict_segments,
)
from src.prediction_history import read_history, record_prediction
from src.ui_theme import apply_theme


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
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
EMOTION_COLORS = {
    "Neutral": ("#E5E7EB", "#26334C"),
    "Calm": ("#CCFBF1", "#115E59"),
    "Happy": ("#FEF3C7", "#713F12"),
    "Sad": ("#DBEAFE", "#1E3A8A"),
    "Angry": ("#FEE2E2", "#7F1D1D"),
    "Fearful": ("#EDE9FE", "#4C1D95"),
    "Disgust": ("#DCFCE7", "#14532D"),
    "Surprised": ("#FFEDD5", "#7C2D12"),
}
EMOTION_ACCENTS = {
    "Neutral": "#64748B",
    "Calm": "#12B8A6",
    "Happy": "#EAB308",
    "Sad": "#356DF3",
    "Angry": "#DC2626",
    "Fearful": "#7C3AED",
    "Disgust": "#16A34A",
    "Surprised": "#FF9F43",
}
NAV_ITEMS = [
    "⌂  Home",
    "◉  Emotion Detection",
    "◷  Emotion Timeline",
    "▥  Model Performance",
    "≡  History",
    "ⓘ  About",
]
NAV_PAGE = {item: item.split(maxsplit=1)[1] for item in NAV_ITEMS}
MAX_UPLOAD_MB = 25


st.set_page_config(
    page_title="SPEECH EMOTION AI",
    page_icon="S",
    layout="wide",
)
apply_theme()


@st.cache_resource
def get_model_bundle() -> ModelBundle:
    return load_model_bundle()


def read_dataset_info() -> tuple[int, int, int]:
    dataset_path = RESULTS_DIR / "ravdess_mfcc_dataset.csv"
    if not dataset_path.is_file():
        return 0, 0, 0
    dataframe = pd.read_csv(dataset_path, usecols=["Actor", "Emotion"])
    return len(dataframe), dataframe["Actor"].nunique(), dataframe["Emotion"].nunique()


def uploaded_signal(uploaded_file) -> tuple[AudioSignal | None, str | None]:
    if uploaded_file is None:
        return None, None
    data = uploaded_file.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Please choose a WAV file smaller than {MAX_UPLOAD_MB} MB.")
        return None, None
    fingerprint = hashlib.sha256(data).hexdigest()
    try:
        signal = load_wav(data, uploaded_file.name)
    except AudioInputError as exc:
        st.error(str(exc))
        return None, fingerprint
    st.audio(data, format="audio/wav")
    return signal, fingerprint


def waveform_figure(signal: AudioSignal) -> go.Figure:
    stride = max(1, len(signal.samples) // 40000)
    sample_indices = np.arange(0, len(signal.samples), stride)
    figure = go.Figure(
        go.Scatter(
            x=sample_indices / signal.sample_rate,
            y=signal.samples[::stride],
            mode="lines",
            line={"color": "#12B8A6", "width": 1},
            name="Amplitude",
        )
    )
    figure.update_layout(
        title="Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_white",
        height=300,
        margin={"l": 20, "r": 20, "t": 45, "b": 35},
    )
    return figure


def spectrogram_figure(signal: AudioSignal) -> go.Figure:
    stft = librosa.stft(signal.samples)
    magnitude = np.abs(stft)
    peak = float(np.max(magnitude))
    decibels = (
        librosa.amplitude_to_db(magnitude, ref=peak)
        if peak > 0
        else np.full_like(magnitude, -80.0)
    )
    frame_stride = max(1, decibels.shape[1] // 1200)
    times = librosa.frames_to_time(
        np.arange(decibels.shape[1])[::frame_stride],
        sr=signal.sample_rate,
    )
    frequencies = librosa.fft_frequencies(sr=signal.sample_rate)
    figure = go.Figure(
        go.Heatmap(
            x=times,
            y=frequencies,
            z=decibels[:, ::frame_stride],
            colorscale="Blues",
            colorbar={"title": "dB"},
        )
    )
    figure.update_layout(
        title="Magnitude Spectrogram",
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        template="plotly_white",
        height=380,
        margin={"l": 20, "r": 20, "t": 45, "b": 35},
    )
    return figure


def mfcc_figure(signal: AudioSignal) -> go.Figure:
    coefficients = librosa.feature.mfcc(
        y=signal.samples,
        sr=signal.sample_rate,
        n_mfcc=13,
    )
    frame_stride = max(1, coefficients.shape[1] // 1200)
    times = librosa.frames_to_time(
        np.arange(coefficients.shape[1])[::frame_stride],
        sr=signal.sample_rate,
    )
    figure = go.Figure(
        go.Heatmap(
            x=times,
            y=np.arange(1, coefficients.shape[0] + 1),
            z=coefficients[:, ::frame_stride],
            colorscale="Blues",
            colorbar={"title": "MFCC"},
        )
    )
    figure.update_layout(
        title="MFCC Coefficients",
        xaxis_title="Time (seconds)",
        yaxis_title="Coefficient",
        template="plotly_white",
        height=340,
        margin={"l": 20, "r": 20, "t": 45, "b": 35},
    )
    return figure


def acoustic_series_figure(signal: AudioSignal) -> go.Figure:
    series = extract_acoustic_series(signal)
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=list(series),
        vertical_spacing=0.12,
    )
    for row, (name, (times, values)) in enumerate(series.items(), start=1):
        figure.add_trace(
            go.Scatter(
                x=times,
                y=values,
                mode="lines",
                line={"color": "#12B8A6", "width": 1.4},
                name=name,
            ),
            row=row,
            col=1,
        )
    figure.update_xaxes(title_text="Time (seconds)", row=3, col=1)
    figure.update_layout(
        template="plotly_white",
        height=650,
        showlegend=False,
        margin={"l": 25, "r": 20, "t": 55, "b": 35},
    )
    return figure


def render_audio_analysis(signal: AudioSignal) -> None:
    waveform_column, spectrogram_column = st.columns(2)
    with waveform_column:
        st.plotly_chart(
            waveform_figure(signal),
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
    with spectrogram_column:
        st.plotly_chart(
            spectrogram_figure(signal),
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
    with st.expander("Explore additional acoustic details"):
        mfcc_column, acoustic_column = st.columns(2)
        with mfcc_column:
            st.plotly_chart(
                mfcc_figure(signal),
                width="stretch",
                config={"displayModeBar": False, "responsive": True},
            )
        with acoustic_column:
            st.plotly_chart(
                acoustic_series_figure(signal),
                width="stretch",
                config={"displayModeBar": False, "responsive": True},
            )
        st.caption(
            "These visualizations describe sound patterns. They do not establish "
            "a speaker's psychological state."
        )


def render_emotion_card(emotion: str, confidence: float | None, confidence_label: str) -> None:
    accent = EMOTION_ACCENTS.get(emotion, "#12B8A6")
    confidence_text = "Not provided by this model"
    if confidence is not None:
        confidence_text = f"{confidence_label}: {confidence:.1%}"
    st.markdown(
        f"""
        <section class="prediction-panel" style="--emotion-color:{accent}">
          <div class="prediction-kicker">Acoustic prediction</div>
          <h2 class="prediction-emotion">{emotion}</h2>
          <div class="prediction-meta">
            <span><strong>Confidence estimate:</strong> {confidence_text}</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(bundle: ModelBundle | None) -> None:
    emotion_icons = {
        "Happy": "sentiment_satisfied",
        "Sad": "sentiment_dissatisfied",
        "Angry": "mood_bad",
        "Fearful": "psychology",
        "Neutral": "sentiment_neutral",
        "Calm": "spa",
        "Disgust": "sick",
        "Surprised": "sentiment_excited",
    }
    st.markdown(
        """
        <section class="hero" aria-labelledby="home-title">
          <div>
            <div class="eyebrow">Speech analysis, made approachable</div>
            <h1 class="hero-title" id="home-title">
              Every voice tells a story. Discover the emotions behind speech.
            </h1>
            <p class="hero-copy">
              An interactive speech analysis platform that explores acoustic
              patterns and predicts emotion categories from uploaded audio.
            </p>
          </div>
          <aside class="hero-aside" aria-label="How speech is analyzed">
            <h2 class="hero-aside-title">From voice to insight</h2>
            <div class="flow-row"><span class="flow-number">01</span> Your speech recording</div>
            <div class="flow-row"><span class="flow-number">02</span> Sound patterns are explored</div>
            <div class="flow-row"><span class="flow-number">03</span> A clear emotion prediction</div>
          </aside>
        </section>
        """,
        unsafe_allow_html=True,
    )
    start_column, how_column = st.columns([1, 1])
    with start_column:
        st.button(
            "Start Emotion Analysis",
            type="primary",
            icon=":material/graphic_eq:",
            width="stretch",
            on_click=select_emotion_detection,
        )
    with how_column:
        st.markdown(
            '<a class="secondary-cta" href="#how-it-works">'
            '<span class="material-symbols-outlined" aria-hidden="true">explore</span>'
            '&nbsp; Explore How It Works</a>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="section-intro">
          <h2>Eight ways a voice can feel</h2>
          <p>Explore the emotion categories available in this experience.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    emotion_tiles = []
    for emotion in ("Happy", "Sad", "Angry", "Fearful", "Neutral", "Calm", "Disgust", "Surprised"):
        accent = EMOTION_ACCENTS[emotion]
        icon = emotion_icons[emotion]
        emotion_tiles.append(
            f'<div class="emotion-tile" style="--emotion-color:{accent}">'
            f'<span class="material-symbols-outlined emotion-symbol" aria-hidden="true">{icon}</span>'
            f'<span>{emotion}</span></div>'
        )
    st.markdown(
        f'<div class="emotion-grid" role="list">{"".join(emotion_tiles)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-intro" id="how-it-works">
          <h2>How it works</h2>
          <p>A simple process from recording to result.</p>
        </div>
        <div class="steps-grid">
          <article class="step-tile">
            <span class="step-kicker">01</span>
            <h3>Upload your audio</h3>
            <p>Choose a WAV recording from your device.</p>
          </article>
          <article class="step-tile">
            <span class="step-kicker">02</span>
            <h3>Analyse speech patterns</h3>
            <p>The system explores acoustic qualities in the recording.</p>
          </article>
          <article class="step-tile">
            <span class="step-kicker">03</span>
            <h3>Explore the result</h3>
            <p>Review the prediction and the audio visualizations.</p>
          </article>
        </div>
        <div class="disclaimer">
          Results represent acoustic emotion predictions and should not be treated
          as a definitive assessment of a person's psychological state.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_emotion_detection(bundle: ModelBundle | None) -> None:
    st.markdown(
        '<h1 class="page-heading">Emotion Detection</h1>'
        '<p class="page-lede">Upload a voice recording to explore its predicted emotion.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="step-heading">STEP 1 &nbsp; Upload your audio</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Drag and drop your audio here, or browse files",
        type=["wav"],
        key="emotion_detection_upload",
        max_upload_size=MAX_UPLOAD_MB,
        help=f"WAV audio only. Maximum file size: {MAX_UPLOAD_MB} MB.",
    )
    st.markdown(
        f'<p class="upload-hint">Supported format: WAV &nbsp;·&nbsp; '
        f'Maximum file size: {MAX_UPLOAD_MB} MB &nbsp;·&nbsp; '
        "Minimum duration: 0.5 seconds</p>",
        unsafe_allow_html=True,
    )
    if uploaded is not None and uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Please choose a WAV file smaller than {MAX_UPLOAD_MB} MB.")
        return
    if uploaded is not None:
        st.markdown(
            '<div class="step-heading">STEP 2 &nbsp; Listen to the audio</div>',
            unsafe_allow_html=True,
        )
    signal, fingerprint = uploaded_signal(uploaded)
    if uploaded is None:
        return
    if signal is None:
        return
    st.markdown(
        f'<p class="upload-hint"><strong>{signal.filename}</strong>'
        f' &nbsp;·&nbsp; {signal.duration_seconds:.1f} seconds</p>',
        unsafe_allow_html=True,
    )
    if bundle is None:
        st.warning("A valid selected model is required for prediction.")
        return
    st.markdown(
        '<div class="step-heading">STEP 3 &nbsp; Analyse emotion</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "Analyse Speech",
        type="primary",
        icon=":material/graphic_eq:",
        width="stretch",
        key="predict_emotion",
    ):
        try:
            with st.spinner("Analyzing the recording..."):
                result = predict_emotion(signal, bundle)
            st.session_state["last_prediction"] = {
                "fingerprint": fingerprint,
                "filename": signal.filename,
                "result": result,
            }
            try:
                record_prediction(
                    signal.filename,
                    str(result["emotion"]),
                    result["confidence"],
                    confidence_label=result["confidence_label"],
                )
            except sqlite3.Error as exc:
                st.error(f"Prediction succeeded, but history could not be saved: {exc}")
        except (AudioInputError, ModelArtifactError, ValueError, RuntimeError) as exc:
            st.error(f"Could not analyze this recording: {exc}")

    saved_prediction = st.session_state.get("last_prediction")
    if (
        saved_prediction
        and saved_prediction["fingerprint"] == fingerprint
    ):
        result = saved_prediction["result"]
        render_emotion_card(
            result["emotion"],
            result["confidence"],
            result["confidence_label"],
        )
        st.write(result["explanation"])
        if result["confidence"] is None:
            st.caption(
                "No confidence estimate is available for the selected model."
            )
        else:
            st.caption(
                "The displayed confidence is a model estimate, not a calibrated "
                "probability."
            )
        st.markdown(
            '<div class="step-heading">STEP 4 &nbsp; Explore the result</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Recording duration: {signal.duration_seconds:.1f} seconds")
        render_audio_analysis(signal)


def render_emotion_timeline(bundle: ModelBundle | None) -> None:
    st.markdown(
        '<h1 class="page-heading">Emotion Timeline</h1>'
        '<p class="page-lede">Explore how the model’s acoustic predictions vary across a recording.</p>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Choose a WAV recording",
        type=["wav"],
        key="dynamic_tracking_upload",
        max_upload_size=MAX_UPLOAD_MB,
        help=f"Maximum file size: {MAX_UPLOAD_MB} MB.",
    )
    signal, fingerprint = uploaded_signal(uploaded)
    if uploaded is None:
        st.markdown(
            '<div class="empty-state"><h3>Your timeline will appear here</h3>'
            '<p>Upload a WAV recording to explore emotion predictions across '
            'overlapping audio segments.</p></div>',
            unsafe_allow_html=True,
        )
        return
    if signal is None:
        return
    st.markdown(
        f'<p class="upload-hint"><strong>{signal.filename}</strong> '
        f'&nbsp;·&nbsp; {signal.duration_seconds:.1f} seconds</p>'
        '<p class="upload-hint">Analysis uses overlapping 2.5-second windows.</p>',
        unsafe_allow_html=True,
    )
    if bundle is None:
        st.warning("A valid selected model is required for tracking.")
        return

    if st.button(
        "Build Emotion Timeline",
        type="primary",
        icon=":material/timeline:",
        key="track_segments",
    ):
        try:
            with st.spinner("Analyzing overlapping audio segments..."):
                segments = predict_segments(signal, bundle)
            st.session_state["last_segments"] = {
                "fingerprint": fingerprint,
                "segments": segments,
            }
        except (AudioInputError, ModelArtifactError, ValueError, RuntimeError) as exc:
            st.error(f"Could not analyze the timeline: {exc}")

    saved_segments = st.session_state.get("last_segments")
    if (
        saved_segments
        and saved_segments["fingerprint"] == fingerprint
    ):
        segments = saved_segments["segments"].copy()
        st.markdown('<div class="step-heading">Predictions by segment</div>', unsafe_allow_html=True)
        chart = go.Figure()
        for emotion in EMOTIONS:
            emotion_segments = segments[segments["emotion"] == emotion]
            if emotion_segments.empty:
                continue
            hover_values = [
                [
                    float(row.start_time),
                    float(row.end_time),
                    f"{row.confidence:.1%}"
                    if pd.notna(row.confidence)
                    else "Not available",
                ]
                for row in emotion_segments.itertuples()
            ]
            chart.add_trace(
                go.Bar(
                    x=emotion_segments["end_time"] - emotion_segments["start_time"],
                    base=emotion_segments["start_time"],
                    y=[f"Segment {number}" for number in emotion_segments["segment"]],
                    orientation="h",
                    name=emotion,
                    marker_color=EMOTION_ACCENTS[emotion],
                    customdata=hover_values,
                    hovertemplate=(
                        f"<b>{emotion}</b><br>"
                        "%{customdata[0]:.2f}s – %{customdata[1]:.2f}s"
                        "<br>Model estimate: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
        chart.update_layout(
            barmode="overlay",
            height=max(320, min(680, len(segments) * 42 + 130)),
            template="plotly_white",
            title="Predicted emotion over time",
            xaxis_title="Recording time (seconds)",
            yaxis_title="",
            legend_title_text="Predicted emotion",
            font={"family": "Inter, sans-serif", "color": "#17243A"},
            margin={"l": 20, "r": 20, "t": 65, "b": 35},
        )
        chart.update_yaxes(autorange="reversed", showgrid=False)
        chart.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#E2E8F0")
        st.plotly_chart(
            chart,
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )

        table = segments.copy()
        table = table.rename(
            columns={
                "segment": "Segment",
                "start_time": "Start time (s)",
                "end_time": "End time (s)",
                "emotion": "Predicted emotion",
                "confidence": "Confidence estimate",
            }
        )
        table["Start time (s)"] = table["Start time (s)"].map(lambda value: f"{value:.2f}")
        table["End time (s)"] = table["End time (s)"].map(lambda value: f"{value:.2f}")
        table["Confidence estimate"] = table["Confidence estimate"].map(
            lambda value: f"{value:.1%}" if pd.notna(value) else "Not available"
        )
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence estimate": st.column_config.TextColumn(
                    "Confidence estimate", help="Uncalibrated model estimate when available."
                )
            },
        )
        st.caption(
            "Predicted segment changes are not verified psychological transitions. "
            "Confidence values are uncalibrated model estimates when available."
        )


def render_model_performance(bundle: ModelBundle | None) -> None:
    st.markdown(
        '<h1 class="page-heading">Model Performance</h1>'
        '<p class="page-lede">Evaluation results on speakers not used to fit the selected model.</p>',
        unsafe_allow_html=True,
    )
    report_path = RESULTS_DIR / "classification_report.csv"
    report_frame = (
        pd.read_csv(report_path)
        if report_path.is_file()
        else pd.DataFrame()
    )
    macro = (
        report_frame.loc[report_frame["class_or_average"] == "macro avg"].iloc[0]
        if not report_frame.empty
        else None
    )
    if bundle:
        st.markdown(
            f'<p class="upload-hint"><strong>Selected model:</strong> '
            f'{bundle["model_name"]}</p>',
            unsafe_allow_html=True,
        )
        accuracy, precision, recall, f1_score = st.columns(4)
        accuracy.metric("Held-out test accuracy", f"{bundle['test_accuracy']:.1%}")
        precision.metric(
            "Macro precision",
            f"{macro['precision']:.1%}" if macro is not None else "Unavailable",
        )
        recall.metric(
            "Macro recall",
            f"{macro['recall']:.1%}" if macro is not None else "Unavailable",
        )
        f1_score.metric(
            "Macro F1-score",
            f"{macro['f1-score']:.1%}" if macro is not None else "Unavailable",
        )
        st.caption(
            f"Mean actor-grouped validation accuracy: "
            f"{bundle['validation_accuracy_mean']:.1%}. Validation uses training "
            "actors only; held-out test metrics are reported separately and are "
            "not used for model selection."
        )
        st.markdown(
            '<div class="section-intro"><h2>Per-emotion performance</h2>'
            '<p>Recall on the held-out test actors, shown by emotion category.</p></div>',
            unsafe_allow_html=True,
        )
        per_emotion = report_frame[
            report_frame["class_or_average"].isin(EMOTIONS)
        ].copy()
        if not per_emotion.empty:
            figure = px.bar(
                per_emotion,
                x="per_emotion_accuracy",
                y="class_or_average",
                orientation="h",
                color="class_or_average",
                color_discrete_map=EMOTION_ACCENTS,
                labels={
                    "class_or_average": "Emotion",
                    "per_emotion_accuracy": "Test recall",
                },
            )
            figure.update_layout(
                template="plotly_white",
                showlegend=False,
                xaxis={"range": [0, 1], "tickformat": ".0%", "title": "Test recall"},
                yaxis={"title": "", "categoryorder": "array", "categoryarray": list(reversed(EMOTIONS))},
                font={"family": "Inter, sans-serif", "color": "#17243A"},
                margin={"l": 15, "r": 15, "t": 15, "b": 35},
                height=320,
            )
            figure.update_xaxes(gridcolor="#E2E8F0")
            st.plotly_chart(
                figure,
                width="stretch",
                config={"displayModeBar": False, "responsive": True},
            )

    comparison_path = RESULTS_DIR / "model_comparison.csv"
    if comparison_path.is_file():
        st.markdown(
            '<div class="section-intro"><h2>Model comparison</h2>'
            '<p>Models are ranked by grouped cross-validation accuracy on training actors.</p></div>',
            unsafe_allow_html=True,
        )
        comparison = pd.read_csv(comparison_path)
        comparison_figure = px.bar(
            comparison,
            x="cv_accuracy_mean",
            y="model",
            orientation="h",
            color="selected",
            error_x="cv_accuracy_std",
            color_discrete_map={True: "#173B70", False: "#A8B8D0"},
            labels={
                "cv_accuracy_mean": "Mean grouped CV accuracy",
                "model": "Model",
                "selected": "Selected",
            },
        )
        comparison_figure.update_layout(
            template="plotly_white",
            xaxis={"range": [0, 1], "tickformat": ".0%", "title": "Grouped CV accuracy"},
            yaxis={"title": "", "autorange": "reversed"},
            font={"family": "Inter, sans-serif", "color": "#17243A"},
            margin={"l": 15, "r": 15, "t": 15, "b": 35},
            height=max(260, len(comparison) * 48),
            legend_title_text="Selected model",
        )
        comparison_figure.update_xaxes(gridcolor="#E2E8F0")
        st.plotly_chart(
            comparison_figure,
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True,
        )

    confusion_path = RESULTS_DIR / "confusion_matrix.csv"
    if confusion_path.is_file():
        st.markdown(
            '<div class="section-intro"><h2>Confusion matrix</h2>'
            '<p>Rows are actual labels; columns are model predictions.</p></div>',
            unsafe_allow_html=True,
        )
        confusion = pd.read_csv(confusion_path, index_col=0)
        matrix = go.Figure(
            go.Heatmap(
                z=confusion.to_numpy(dtype=int),
                x=confusion.columns.tolist(),
                y=confusion.index.tolist(),
                colorscale="Blues",
                text=confusion.to_numpy(dtype=int),
                texttemplate="%{text}",
                hovertemplate=(
                    "Actual: %{y}<br>Predicted: %{x}"
                    "<br>Recordings: %{z}<extra></extra>"
                ),
                colorbar={"title": "Recordings"},
            )
        )
        matrix.update_layout(
            template="plotly_white",
            xaxis_title="Predicted emotion",
            yaxis_title="Actual emotion",
            yaxis={"autorange": "reversed"},
            font={"family": "Inter, sans-serif", "color": "#17243A"},
            margin={"l": 15, "r": 15, "t": 20, "b": 75},
            height=510,
        )
        matrix.update_xaxes(tickangle=-35)
        st.plotly_chart(
            matrix,
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )

    if not report_frame.empty:
        st.markdown(
            '<div class="section-intro"><h2>Classification report</h2>'
            '<p>Precision, recall, F1-score, and support for each test-set emotion.</p></div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            report_frame,
            width="stretch",
            hide_index=True,
        )
    elif bundle is not None:
        st.info("Detailed test-set metrics are not available yet.")
    st.caption(
        "The final test set contains actors excluded from training and model selection. "
        "Performance is a dataset result, not a guarantee for other speakers."
    )


def render_history() -> None:
    st.markdown(
        '<h1 class="page-heading">Prediction History</h1>'
        '<p class="page-lede">Your recent analyses on this device.</p>',
        unsafe_allow_html=True,
    )
    try:
        history = read_history()
    except sqlite3.Error as exc:
        st.error(f"Could not read prediction history: {exc}")
        return
    if not history:
        st.markdown(
            '<div class="empty-state"><h3>No saved predictions yet</h3>'
            '<p>When you analyse a recording, its result will appear here. '
            'Audio files themselves are never saved.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Start Emotion Analysis",
            type="primary",
            icon=":material/graphic_eq:",
            on_click=select_emotion_detection,
        )
        return
    history_frame = pd.DataFrame(history)
    history_frame["confidence"] = history_frame["confidence"].map(
        lambda value: f"{value:.1%}" if pd.notna(value) else "Not available"
    )
    history_frame["predicted_at"] = pd.to_datetime(
        history_frame["predicted_at"],
        utc=True,
    ).dt.strftime("%b %d, %Y · %H:%M UTC")
    history_frame = history_frame.rename(
        columns={
            "audio_filename": "Audio filename",
            "predicted_emotion": "Predicted emotion",
            "confidence": "Confidence estimate",
            "confidence_label": "confidence_estimate_type",
            "predicted_at": "Date and time (UTC)",
        }
    )
    history_frame = history_frame[
        [
            "Audio filename",
            "Predicted emotion",
            "Confidence estimate",
            "confidence_estimate_type",
            "Date and time (UTC)",
        ]
    ].rename(columns={"confidence_estimate_type": "Estimate type"})
    st.dataframe(history_frame, width="stretch", hide_index=True)
    st.markdown(
        '<div class="disclaimer">Only prediction details are stored locally. '
        'Uploaded audio is not retained. Confidence scores are model estimates '
        'and may not be calibrated probabilities.</div>',
        unsafe_allow_html=True,
    )


def render_about() -> None:
    st.markdown(
        '<h1 class="page-heading">About Speech Emotion AI</h1>'
        '<p class="page-lede">A clear, responsible way to explore patterns in speech.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <section class="about-section">
          <h3>Project introduction</h3>
          <p>Speech Emotion AI explores whether acoustic patterns in a voice
          recording resemble one of eight emotion categories. It is designed for
          educational and exploratory use, not psychological diagnosis.</p>
        </section>
        <section class="about-section">
          <h3>How the system works</h3>
          <p>Audio is checked and converted to a consistent format. A trained
          model analyzes sound characteristics, then returns an emotion category
          and an optional, uncalibrated confidence estimate. Timeline results
          are generated from overlapping audio segments.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    dataset_rows, actor_count, emotion_count = read_dataset_info()
    dataset_summary = (
        f"The local RAVDESS speech subset used here contains {dataset_rows:,} "
        f"recordings from {actor_count} actors and {emotion_count} emotion categories."
        if dataset_rows
        else "The project is designed to use acted speech from the RAVDESS dataset."
    )
    st.markdown(
        f"""
        <section class="about-section">
          <h3>Dataset and supported emotions</h3>
          <p>{dataset_summary} The labels describe acted recordings and may not
          represent spontaneous speech.</p>
          <p><strong>Categories:</strong> Happy, Sad, Angry, Fearful, Neutral,
          Calm, Disgust, and Surprised.</p>
        </section>
        <section class="about-section">
          <h3>Technology and methodology</h3>
          <p>Python, Streamlit, Librosa, NumPy, pandas, scikit-learn, XGBoost,
          PyTorch, Plotly, Joblib, and SQLite. Evaluation keeps actors separated
          between model selection and the final held-out test set.</p>
        </section>
        <section class="about-section">
          <h3>Limitations</h3>
          <p>Predictions represent acoustic emotion classifications and should
          not be treated as a definitive assessment of a person's psychological
          state. Results may not generalize to spontaneous speech, different
          microphones, languages, or populations. Segment-level changes are not
          verified emotional transitions.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def select_emotion_detection() -> None:
    st.session_state["main_navigation"] = NAV_ITEMS[1]


def main() -> None:
    st.markdown(
        """
        <div class="brandbar" role="group" aria-label="Application brand">
          <div class="brandmark" aria-hidden="true">SA</div>
          <div>
            <div class="brandname" style="color:#173B70!important;opacity:1">
              SPEECH EMOTION AI
            </div>
            <div class="brandnote">Understand the patterns in every voice.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.session_state.get("main_navigation") not in NAV_ITEMS:
        st.session_state["main_navigation"] = NAV_ITEMS[0]
    page_selection = st.pills(
        "Main navigation",
        NAV_ITEMS,
        selection_mode="single",
        label_visibility="collapsed",
        key="main_navigation",
        width="stretch",
        wrap=True,
    )
    page = NAV_PAGE.get(page_selection, "Home")

    bundle = None
    if page in {"Emotion Detection", "Emotion Timeline", "Model Performance"}:
        try:
            bundle = get_model_bundle()
        except (
            FileNotFoundError,
            ModelArtifactError,
            OSError,
            ImportError,
            ValueError,
        ) as exc:
            st.error(f"Selected model could not be loaded: {exc}")

    if page == "Home":
        render_dashboard(bundle)
    elif page == "Emotion Detection":
        render_emotion_detection(bundle)
    elif page == "Emotion Timeline":
        render_emotion_timeline(bundle)
    elif page == "Model Performance":
        render_model_performance(bundle)
    elif page == "History":
        render_history()
    else:
        render_about()
    st.markdown(
        '<div class="footer-note">Speech Emotion AI provides acoustic emotion '
        'predictions, not psychological assessments.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
