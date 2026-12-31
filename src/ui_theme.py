from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,400,0,0&display=swap');

        :root {
            color-scheme: light;
            --navy: #173B70;
            --blue: #356DF3;
            --teal: #12B8A6;
            --page: #F5F8FC;
            --surface: #FFFFFF;
            --text: #17243A;
            --muted: #64748B;
            --border: #E2E8F0;
            --success: #16865B;
            --warning: #E99A32;
            --danger: #D94A4A;
        }

        html, body, [class*="css"], button, input, textarea, select {
            font-family: "Inter", "Manrope", -apple-system, BlinkMacSystemFont,
                "Segoe UI", sans-serif;
        }
        .stApp {
            background: var(--page);
            color: var(--text);
        }
        [data-testid="stHeader"] {
            background: rgba(245, 248, 252, 0.92);
        }
        [data-testid="stAppDeployButton"],
        [data-testid="stDeployButton"],
        .stAppDeployButton {
            display: none !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1240px;
            padding-top: 1.2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3, h4 {
            color: var(--text);
            letter-spacing: -0.025em;
        }
        h1 {
            font-size: clamp(2rem, 4vw, 2.5rem);
            font-weight: 700;
            line-height: 1.16;
        }
        h2 { font-size: 1.7rem; font-weight: 650; line-height: 1.25; }
        h3 { font-size: 1.3rem; font-weight: 650; line-height: 1.35; }
        p, li {
            color: var(--text);
            font-size: 1rem;
            line-height: 1.65;
        }
        label, [data-testid="stCaptionContainer"] {
            color: var(--muted);
            font-size: 0.9rem;
        }
        a { color: var(--blue); }
        a:focus-visible, button:focus-visible, input:focus-visible,
        [role="radio"]:focus-visible {
            outline: 3px solid rgba(53, 109, 243, 0.42) !important;
            outline-offset: 3px !important;
        }
        [data-testid="stPills"] {
            width: 100%;
            padding: 0.3rem;
            border: 1px solid var(--border);
            border-radius: 0.75rem;
            background: var(--surface);
        }
        [data-testid="stPills"] button {
            min-height: 2.5rem;
            border-radius: 0.5rem;
            color: var(--muted);
            font-size: 0.88rem;
            font-weight: 550;
        }
        [data-testid="stPills"] button[aria-pressed="true"] {
            background: #EAF0FC;
            color: var(--navy) !important;
            box-shadow: inset 0 0 0 1px #D5E1F8;
            font-weight: 650;
        }
        [data-testid="stPills"] button[aria-pressed="true"] * {
            color: var(--navy) !important;
        }
        div[data-testid="stMetric"] {
            min-height: 7.25rem;
            padding: 1rem 1.1rem;
            border: 1px solid var(--border);
            border-radius: 0.75rem;
            background: var(--surface);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-size: 0.87rem;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"] {
            color: var(--text);
            font-size: 1.65rem;
            font-weight: 650;
        }
        .stButton > button, .stLinkButton > a {
            min-height: 2.9rem;
            padding: 0.65rem 1rem;
            border-radius: 0.55rem;
            font-size: 0.95rem;
            font-weight: 600;
            transition: background-color 120ms ease, border-color 120ms ease;
        }
        [data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
            background: var(--blue);
            border-color: var(--blue);
            color: white !important;
        }
        [data-testid="stBaseButton-primary"] *,
        .stButton > button[kind="primary"] * {
            color: white !important;
        }
        [data-testid="stBaseButton-primary"]:hover,
        .stButton > button[kind="primary"]:hover {
            background: #2857CC;
            border-color: #2857CC;
            color: white !important;
        }
        [data-testid="stBaseButton-secondary"],
        .stButton > button[kind="secondary"], .stLinkButton > a {
            color: var(--navy);
            background: white;
            border: 1px solid var(--border);
        }
        .stButton > button[kind="secondary"]:hover, .stLinkButton > a:hover {
            border-color: #B8C8E2;
            color: var(--navy);
            background: #F8FAFD;
        }
        [data-testid="stFileUploaderDropzone"] {
            min-height: 10rem;
            border: 1.5px dashed #A9B9D0;
            border-radius: 0.8rem;
            background: white;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--blue);
            background: #F9FBFF;
        }
        [data-testid="stFileUploaderDropzone"] button {
            min-height: 2.5rem;
            border-radius: 0.5rem;
        }
        [data-testid="stAudio"] { width: 100%; }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--border);
            border-radius: 0.7rem;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            border: 1px solid var(--border);
            border-radius: 0.65rem;
            background: white;
        }
        [data-testid="stAlert"] { border-radius: 0.65rem; }
        .brandbar {
            display: flex;
            align-items: center;
            gap: 0.8rem;
            margin: 0.2rem 0 1rem;
        }
        .brandmark {
            display: grid;
            width: 2.5rem;
            height: 2.5rem;
            place-items: center;
            border-radius: 0.65rem;
            background: var(--navy);
            color: white;
            font-size: 0.9rem;
            font-weight: 750;
            letter-spacing: -0.04em;
        }
        .brandname {
            color: var(--navy) !important;
            font-size: 1rem;
            font-weight: 750;
            letter-spacing: 0.07em;
        }
        .brandnote {
            margin-top: 0.1rem;
            color: var(--muted);
            font-size: 0.82rem;
        }
        .hero {
            display: grid;
            grid-template-columns: minmax(0, 1.35fr) minmax(260px, 0.75fr);
            gap: 2rem;
            align-items: center;
            padding: clamp(1.5rem, 4vw, 3rem);
            border: 1px solid var(--border);
            border-radius: 0.9rem;
            background: white;
        }
        .eyebrow, .step-kicker {
            color: var(--blue);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .hero-title {
            max-width: 740px;
            margin: 0.7rem 0 0.9rem;
            color: var(--navy);
            font-size: clamp(2rem, 3.5vw, 2.5rem);
            font-weight: 700;
            line-height: 1.14;
            letter-spacing: -0.04em;
        }
        .hero-copy {
            max-width: 660px;
            margin: 0;
            color: var(--muted);
            font-size: 1.05rem;
            line-height: 1.7;
        }
        .hero-aside {
            padding: 1.35rem;
            border-radius: 0.7rem;
            background: #F3F6FB;
        }
        .hero-aside-title {
            margin: 0 0 1rem;
            color: var(--navy) !important;
            font-size: 1.1rem !important;
            font-weight: 650 !important;
        }
        .flow-row {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.65rem 0;
            border-top: 1px solid var(--border);
            color: var(--text);
            font-size: 0.91rem;
        }
        .flow-number {
            color: var(--blue);
            font-size: 0.8rem;
            font-weight: 700;
        }
        .section-intro {
            margin: 2rem 0 0.85rem;
        }
        .section-intro p {
            margin: 0.2rem 0 0;
            color: var(--muted);
            font-size: 0.95rem;
        }
        .emotion-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
        }
        .emotion-tile {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-height: 3.5rem;
            padding: 0.75rem 0.9rem;
            border: 1px solid var(--border);
            border-radius: 0.65rem;
            background: white;
            color: var(--text);
            font-size: 0.95rem;
            font-weight: 600;
        }
        .material-symbols-outlined {
            font-family: "Material Symbols Outlined";
            font-weight: normal;
            font-style: normal;
            font-size: 1.25rem;
            line-height: 1;
            letter-spacing: normal;
            text-transform: none;
            display: inline-block;
            white-space: nowrap;
            direction: ltr;
            -webkit-font-feature-settings: "liga";
            -webkit-font-smoothing: antialiased;
        }
        .emotion-symbol {
            color: var(--emotion-color, var(--navy));
            font-size: 1.3rem;
        }
        .secondary-cta, .stMarkdown a.secondary-cta {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            min-height: 2.9rem;
            padding: 0.65rem 1rem;
            border: 1px solid var(--border);
            border-radius: 0.55rem;
            background: white;
            color: var(--navy);
            font-size: 0.95rem;
            font-weight: 600;
            text-decoration: none !important;
            text-decoration-line: none !important;
        }
        .secondary-cta:hover {
            border-color: #B8C8E2;
            background: #F8FAFD;
            color: var(--navy);
        }
        .emotion-dot {
            width: 0.62rem;
            height: 0.62rem;
            flex: 0 0 auto;
            border-radius: 50%;
            background: var(--emotion-color);
        }
        .steps-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 0.85rem;
        }
        .step-tile {
            padding: 1.05rem 1.15rem;
            border-left: 2px solid var(--teal);
            background: white;
        }
        .step-tile h3 {
            margin: 0.3rem 0 0.2rem;
            font-size: 1rem;
        }
        .step-tile p {
            margin: 0;
            color: var(--muted);
            font-size: 0.9rem;
        }
        .page-heading {
            margin: 0.2rem 0 0.35rem;
            color: var(--navy);
            font-size: clamp(1.9rem, 3vw, 2.3rem);
            font-weight: 700;
            letter-spacing: -0.035em;
        }
        .page-lede {
            margin: 0 0 1.4rem;
            color: var(--muted);
            font-size: 1rem;
        }
        .step-heading {
            margin: 1.3rem 0 0.65rem;
            color: var(--text);
            font-size: 1.05rem;
            font-weight: 650;
        }
        .upload-hint, .disclaimer {
            color: var(--muted);
            font-size: 0.88rem;
            line-height: 1.6;
        }
        .prediction-panel {
            margin: 1rem 0;
            padding: 1.25rem 1.4rem;
            border: 1px solid var(--border);
            border-left: 4px solid var(--emotion-color, var(--teal));
            border-radius: 0.7rem;
            background: white;
        }
        .prediction-kicker {
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .prediction-emotion {
            margin: 0.2rem 0 0.6rem;
            color: var(--emotion-color, var(--navy));
            font-size: clamp(1.75rem, 4vw, 2.25rem);
            font-weight: 700;
            line-height: 1.2;
        }
        .prediction-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem 1.5rem;
            color: var(--muted);
            font-size: 0.9rem;
        }
        .prediction-meta strong { color: var(--text); font-weight: 600; }
        .empty-state {
            padding: 2rem 1.5rem;
            border: 1px dashed #C8D3E1;
            border-radius: 0.75rem;
            background: white;
            text-align: center;
        }
        .empty-state h3 { margin: 0 0 0.4rem; }
        .empty-state p {
            max-width: 500px;
            margin: 0 auto;
            color: var(--muted);
            font-size: 0.95rem;
        }
        .disclaimer {
            margin-top: 1.2rem;
            padding: 0.75rem 0.9rem;
            border-left: 3px solid var(--teal);
            background: #F0FAF8;
        }
        .about-section {
            margin: 0.9rem 0;
            padding: 1.15rem 1.25rem;
            border: 1px solid var(--border);
            border-radius: 0.7rem;
            background: white;
        }
        .about-section h3 { margin: 0 0 0.45rem; font-size: 1.05rem; }
        .about-section p, .about-section li {
            color: var(--muted);
            font-size: 0.94rem;
        }
        .footer-note {
            margin-top: 2rem;
            padding-top: 0.8rem;
            border-top: 1px solid var(--border);
            color: var(--muted);
            font-size: 0.82rem;
        }
        @media (max-width: 760px) {
            [data-testid="stMainBlockContainer"] {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .hero {
                grid-template-columns: minmax(0, 1fr);
                gap: 1.2rem;
            }
            .emotion-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .steps-grid { grid-template-columns: minmax(0, 1fr); gap: 0.6rem; }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
                gap: 0.65rem;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.65rem);
                min-width: calc(50% - 0.65rem);
            }
        }
        @media (max-width: 520px) {
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100%;
                min-width: 100%;
            }
            .brandnote { display: none; }
            .brandbar { margin-bottom: 0.7rem; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                scroll-behavior: auto !important;
                transition-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
