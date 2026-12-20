from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = MODELS_DIR / "monthly_charges_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"
LOOPY_FILES = {
    "idle": ASSETS_DIR / "loopy_idle.png",
    "happy": ASSETS_DIR / "loopy_happy.png",
    "thinking": ASSETS_DIR / "loopy_thinking.png",
    "excited": ASSETS_DIR / "loopy_excited.png",
    "shocked": ASSETS_DIR / "loopy_shocked.png",
    "chill": ASSETS_DIR / "loopy_chill.png",
}

LOOPY_POKE_LINES = [
    ("happy", "Hai hai! Loopy siap bantu kamu hitung estimasi biaya Telco hari ini~ 🌸"),
    ("excited", "Yeay disapa! Semangat praktikum dan eksplorasi datanya ya~ ✨💖"),
    ("chill", "Istirahat dulu yuk sambil minum boba stroberi bareng Loopy~ 🧋🍓"),
    ("thinking", "Psst... tau nggak? Layanan Internet itu faktor paling berpengaruh di model ini lho! 🤓"),
    ("idle", "Loopy lagi mantau terus nih, coba deh ubah-ubah slider di halaman Prediksi! 🎀"),
]

FEATURE_ORDER = [
    "tenure",
    "PhoneService",
    "StreamingTV",
    "InternetService",
    "PaperlessBilling",
]
BINARY_FEATURES = FEATURE_ORDER[1:]

FEATURE_LABELS = {
    "tenure": "Lama Berlangganan",
    "PhoneService": "Layanan Telepon",
    "StreamingTV": "Streaming TV",
    "InternetService": "Layanan Internet",
    "PaperlessBilling": "Tagihan Digital (Paperless)",
}

PRESETS: dict[str, dict[str, Any]] = {
    "Paket Hemat": {
        "desc": "Telepon saja, 6 bulan",
        "tenure": 6,
        "phone": True,
        "internet": False,
        "streaming": False,
        "paperless": False,
    },
    "Internet Standar": {
        "desc": "Telepon + Internet, 24 bulan",
        "tenure": 24,
        "phone": True,
        "internet": True,
        "streaming": False,
        "paperless": True,
    },
    "Paket Lengkap": {
        "desc": "Semua layanan aktif, 48 bulan",
        "tenure": 48,
        "phone": True,
        "internet": True,
        "streaming": True,
        "paperless": True,
    },
}

st.set_page_config(
    page_title="Telco Charge — Estimasi Biaya Bulanan",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Visual System: Soft Pink Feminine 2026 (Blush Glass, Gentle Rose, Cozy Mascot)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    :root {
        --ink: #3b192b;
        --ink-2: #62374f;
        --muted: #8a6076;
        --pink-50: #fff7fa;
        --pink-100: #ffeef5;
        --pink-200: #fbd3e4;
        --pink-300: #f6a7c8;
        --pink-500: #ec4899;
        --pink-600: #db2777;
        --pink-700: #be185d;
        --line: rgba(244, 180, 208, 0.72);
        --glass: rgba(255, 255, 255, 0.86);
        --shadow-soft: 0 14px 34px -14px rgba(219, 39, 119, 0.16);
        --shadow-card: 0 6px 20px -10px rgba(88, 28, 58, 0.08);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 5%, rgba(251, 207, 232, 0.44), transparent 34%),
            radial-gradient(circle at 92% 8%, rgba(253, 226, 243, 0.46), transparent 36%),
            radial-gradient(circle at 50% 100%, rgba(245, 208, 254, 0.22), transparent 42%),
            var(--pink-50);
    }

    [data-testid="stHeader"] {
        background: rgba(255, 244, 249, 0.86) !important;
        backdrop-filter: blur(14px);
        border-bottom: 1px solid rgba(244, 180, 208, 0.45);
    }

    .block-container {
        max-width: 1320px;
        padding-top: 4.5rem !important;
        padding-bottom: 3.5rem;
    }

    /* Ensure primary pink buttons always have crisp white text */
    button[kind="primary"],
    button[kind="primary"] p,
    button[kind="primary"] span,
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="stBaseButton-primary"] span {
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255, 238, 246, 0.95) 0%, rgba(255, 247, 250, 0.97) 100%);
        border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 2.2rem !important;
    }

    .brand-box {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 2px 20px 2px;
    }
    .brand-avatar {
        width: 46px;
        height: 46px;
        border-radius: 14px;
        object-fit: cover;
        border: 2px solid #f9a8d4;
        box-shadow: 0 8px 18px -6px rgba(236, 72, 153, 0.35);
        flex-shrink: 0;
    }
    .brand-icon {
        width: 44px;
        height: 44px;
        display: grid;
        place-items: center;
        border-radius: 14px;
        background: linear-gradient(135deg, #ec4899 0%, #f472b6 100%);
        color: #ffffff;
        font: 800 14px 'Plus Jakarta Sans', sans-serif;
        box-shadow: 0 8px 18px -6px rgba(236, 72, 153, 0.42);
    }
    .brand-name {
        color: var(--ink);
        font: 800 16px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .brand-sub {
        color: var(--muted);
        font-size: 12px;
        font-weight: 500;
        margin-top: 2px;
    }
    .side-section {
        color: #9d6884;
        font: 700 11px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 8px 0 10px 2px;
    }
    .side-status {
        display: flex;
        align-items: center;
        gap: 10px;
        color: var(--ink-2);
        font-size: 13px;
        font-weight: 500;
        padding: 11px 13px;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.84);
        box-shadow: var(--shadow-card);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #ec4899;
        box-shadow: 0 0 0 4px rgba(236, 72, 153, 0.18);
        flex-shrink: 0;
    }

    /* Typography */
    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.025em;
    }
    p, li, label {
        color: var(--ink-2);
        font-size: 14px;
    }

    .page-kicker {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(236, 72, 153, 0.10);
        color: var(--pink-600);
        border: 1px solid rgba(236, 72, 153, 0.24);
        border-radius: 999px;
        padding: 4px 13px;
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .page-title {
        color: var(--ink);
        font: 800 32px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.035em;
        line-height: 1.12;
        margin: 0 0 8px 0;
    }
    .page-subtitle {
        color: var(--muted);
        font-size: 15px;
        line-height: 1.55;
        margin-bottom: 20px;
        max-width: 720px;
    }
    .section-label {
        color: var(--pink-600);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin: 24px 0 12px 0;
    }

    /* Soft Pink Feminine Hero with Mascot */
    .hero-card {
        position: relative;
        overflow: hidden;
        border-radius: 24px;
        padding: 28px 32px;
        margin: 6px 0 20px 0;
        background: linear-gradient(135deg, #ffffff 0%, #fff0f6 52%, #fce7f3 100%);
        border: 1px solid rgba(249, 168, 212, 0.72);
        box-shadow: var(--shadow-soft);
        display: grid;
        grid-template-columns: 1.35fr 0.72fr 0.58fr;
        gap: 22px;
        align-items: center;
    }
    .hero-card::after {
        content: '';
        position: absolute;
        width: 280px;
        height: 280px;
        border-radius: 50%;
        right: -50px;
        top: -120px;
        background: radial-gradient(circle, rgba(244, 114, 182, 0.18) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero-badge {
        display: inline-block;
        color: var(--pink-700);
        background: rgba(255, 255, 255, 0.90);
        border: 1px solid rgba(249, 168, 212, 0.85);
        border-radius: 999px;
        padding: 4px 13px;
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        margin-bottom: 12px;
    }
    .hero-title {
        color: var(--ink);
        font: 800 28px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.03em;
        line-height: 1.18;
        margin: 0 0 10px 0;
    }
    .hero-copy {
        color: var(--ink-2);
        font-size: 14.5px;
        line-height: 1.6;
        margin: 0;
        max-width: 540px;
    }
    .hero-stat-box {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(249, 168, 212, 0.75);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: var(--shadow-card);
        position: relative;
        z-index: 1;
    }
    .hero-stat-label {
        color: var(--muted);
        font: 600 12px 'Plus Jakarta Sans', sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .hero-stat-value {
        color: var(--pink-600);
        font: 800 32px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.03em;
        font-variant-numeric: tabular-nums;
        margin: 4px 0 4px 0;
    }
    .hero-stat-note {
        color: var(--muted);
        font-size: 12.5px;
        line-height: 1.45;
    }
    .hero-mascot-wrap {
        display: flex;
        justify-content: center;
        align-items: center;
        position: relative;
        z-index: 1;
    }
    .hero-mascot {
        width: 172px;
        height: 172px;
        border-radius: 26px;
        object-fit: cover;
        border: 3px solid rgba(255, 255, 255, 0.95);
        box-shadow: 0 14px 28px -10px rgba(219, 39, 119, 0.28);
    }

    /* Metric Bento Strip */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
    }
    .metric-card {
        background: var(--glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: var(--shadow-card);
    }
    .metric-name {
        color: var(--muted);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .metric-number {
        color: var(--ink);
        font: 800 28px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.03em;
        font-variant-numeric: tabular-nums;
        margin: 6px 0 4px 0;
    }
    .metric-hint {
        color: var(--muted);
        font-size: 12.5px;
        line-height: 1.4;
    }

    /* Data Summary Rail */
    .data-rail {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
    }
    .rail-item {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 14px 18px;
    }
    .rail-label {
        color: var(--muted);
        font-size: 12px;
        font-weight: 600;
    }
    .rail-value {
        color: var(--ink);
        font: 700 20px 'Plus Jakarta Sans', sans-serif;
        font-variant-numeric: tabular-nums;
        margin-top: 4px;
    }

    /* Glass Panels & Step Cards */
    .glass-panel {
        background: var(--glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: var(--shadow-card);
        height: 100%;
    }
    .step-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
    }
    .step-badge {
        display: grid;
        place-items: center;
        width: 28px;
        height: 28px;
        border-radius: 10px;
        background: var(--pink-100);
        color: var(--pink-600);
        font: 800 12px 'Plus Jakarta Sans', sans-serif;
        flex-shrink: 0;
    }
    .step-title {
        color: var(--ink);
        font: 700 15px 'Plus Jakarta Sans', sans-serif;
    }
    .step-desc {
        color: var(--muted);
        font-size: 13.5px;
        line-height: 1.5;
        margin-left: 38px;
    }

    /* Luminous Soft-Pink Result Panel */
    .result-card {
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        padding: 24px 26px;
        background: linear-gradient(135deg, #db2777 0%, #ec4899 55%, #f472b6 100%);
        color: #ffffff;
        box-shadow: 0 18px 36px -14px rgba(219, 39, 119, 0.40);
        border: 1px solid rgba(251, 207, 232, 0.55);
    }
    .result-card::after {
        content: '';
        position: absolute;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        right: -55px;
        top: -85px;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.25) 0%, transparent 70%);
        pointer-events: none;
    }
    .result-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 14px;
    }
    .result-mascot {
        width: 64px;
        height: 64px;
        border-radius: 18px;
        object-fit: cover;
        border: 2px solid rgba(255, 255, 255, 0.85);
        box-shadow: 0 8px 18px -6px rgba(131, 24, 67, 0.35);
        flex-shrink: 0;
        position: relative;
        z-index: 1;
    }
    .result-kicker {
        color: rgba(255, 241, 247, 0.94);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }
    .result-value-row {
        display: flex;
        align-items: baseline;
        gap: 8px;
        margin: 8px 0 6px 0;
    }
    .result-number {
        color: #ffffff;
        font: 800 40px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.04em;
        font-variant-numeric: tabular-nums;
        line-height: 1.05;
    }
    .result-unit {
        color: rgba(255, 241, 247, 0.92);
        font: 600 15px 'Inter', sans-serif;
    }
    .result-caption {
        color: rgba(255, 241, 247, 0.92);
        font-size: 13px;
        line-height: 1.5;
        margin-bottom: 14px;
    }
    .pill-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 7px;
    }
    .info-pill {
        display: inline-flex;
        align-items: center;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.34);
        color: #ffffff;
        backdrop-filter: blur(6px);
    }
    .info-pill-off {
        background: rgba(80, 7, 36, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: rgba(255, 241, 247, 0.84);
    }

    /* Domain & Validation Notice Banners */
    .notice-amber {
        margin-top: 12px;
        padding: 13px 15px;
        border-radius: 16px;
        background: #fffbeb;
        border: 1px solid #fcd34d;
        color: #78350f;
        font-size: 13px;
        line-height: 1.5;
    }
    .notice-red {
        padding: 18px 20px;
        border-radius: 18px;
        background: #fff1f2;
        border: 1px solid #fda4af;
        color: #9f1239;
        font-size: 13.5px;
        line-height: 1.55;
        box-shadow: var(--shadow-card);
    }
    .notice-pink {
        margin-top: 12px;
        padding: 12px 15px;
        border-radius: 16px;
        background: rgba(255, 240, 246, 0.92);
        border: 1px solid var(--pink-200);
        color: var(--ink-2);
        font-size: 13px;
        line-height: 1.5;
    }

    /* Streamlit Native Widget Polish */
    div.stButton > button {
        border-radius: 12px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 14px;
        min-height: 42px;
        transition: all 0.16s ease;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #db2777 0%, #ec4899 100%);
        border: 1px solid #db2777;
        color: #ffffff;
        box-shadow: 0 6px 16px -6px rgba(219, 39, 119, 0.45);
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #be185d 0%, #db2777 100%);
        border-color: #be185d;
        transform: translateY(-1px);
    }
    div.stButton > button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid var(--line);
        color: var(--ink);
    }
    div.stButton > button[kind="secondary"]:hover {
        background: var(--pink-100);
        border-color: var(--pink-300);
        color: var(--pink-700);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--glass);
        border-color: var(--line) !important;
        border-radius: 18px !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.78);
    }

    .footer {
        color: var(--muted);
        font: 600 12px 'Plus Jakarta Sans', sans-serif;
        text-align: right;
        padding-top: 28px;
    }

    @media (max-width: 960px) {
        .hero-card {
            grid-template-columns: 1fr;
            padding: 22px 20px;
        }
        .hero-mascot {
            width: 140px;
            height: 140px;
        }
        .metric-grid {
            grid-template-columns: 1fr;
        }
        .data-rail {
            grid-template-columns: repeat(2, 1fr);
        }
        .page-title {
            font-size: 26px;
        }
        .result-number {
            font-size: 34px;
        }
    }
    
    /* Interactive Loopy Animations & Components */
    @keyframes loopyFloat {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-6px); }
    }
    @keyframes loopyBounce {
        0%, 100% { transform: translateY(0px) scale(1); }
        40% { transform: translateY(-9px) scale(1.04); }
        70% { transform: translateY(-2px) scale(0.99); }
    }
    @keyframes loopyWiggle {
        0%, 100% { transform: rotate(0deg); }
        20% { transform: rotate(-6deg); }
        40% { transform: rotate(6deg); }
        60% { transform: rotate(-4deg); }
        80% { transform: rotate(4deg); }
    }
    @keyframes loopySway {
        0%, 100% { transform: rotate(-2deg) translateY(0px); }
        50% { transform: rotate(2.5deg) translateY(-4px); }
    }
    .loopy-float { animation: loopyFloat 3.0s ease-in-out infinite; }
    .loopy-bounce { animation: loopyBounce 1.7s ease-in-out infinite; }
    .loopy-wiggle { animation: loopyWiggle 0.9s ease-in-out infinite; }
    .loopy-sway { animation: loopySway 3.4s ease-in-out infinite; }

    .brand-avatar {
        width: 48px;
        height: 48px;
        border-radius: 15px;
        object-fit: contain;
        padding: 3px;
        background: linear-gradient(135deg, #fff0f7 0%, #ffd6e9 100%);
        border: 2px solid #f9a8d4;
        box-shadow: 0 8px 18px -6px rgba(236, 72, 153, 0.35);
        flex-shrink: 0;
    }

    .side-loopy-card {
        background: linear-gradient(155deg, rgba(255, 255, 255, 0.94) 0%, rgba(255, 236, 246, 0.94) 100%);
        border: 1.5px solid rgba(244, 168, 204, 0.85);
        border-radius: 18px;
        padding: 14px 12px 12px 12px;
        text-align: center;
        box-shadow: var(--shadow-card);
        margin: 14px 0 10px 0;
    }
    .side-loopy-img {
        width: 112px;
        height: 112px;
        object-fit: contain;
        margin: 0 auto 6px auto;
        display: block;
        filter: drop-shadow(0 8px 14px rgba(219, 39, 119, 0.16));
    }
    .side-loopy-mood {
        display: inline-block;
        background: rgba(236, 72, 153, 0.12);
        color: var(--pink-700);
        border: 1px solid rgba(236, 72, 153, 0.24);
        border-radius: 999px;
        padding: 3px 10px;
        font: 700 11px 'Plus Jakarta Sans', sans-serif;
        margin-bottom: 7px;
    }
    .side-loopy-bubble {
        background: #ffffff;
        border: 1px solid rgba(244, 180, 208, 0.85);
        border-radius: 12px;
        padding: 9px 10px;
        color: var(--ink-2);
        font-size: 12.2px;
        line-height: 1.45;
        text-align: left;
    }

    .hero-mascot {
        width: 158px;
        height: 158px;
        object-fit: contain;
        background: radial-gradient(circle, rgba(255,255,255,0.92) 0%, rgba(255,232,244,0.65) 75%, transparent 100%);
        border-radius: 26px;
        padding: 6px;
        border: 2px solid rgba(249, 168, 212, 0.7);
        box-shadow: 0 14px 28px -12px rgba(219, 39, 119, 0.30);
    }

    .loopy-gallery-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 12px;
        margin-top: 6px;
    }
    .loopy-gallery-card {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 12px 10px;
        text-align: center;
        box-shadow: var(--shadow-card);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .loopy-gallery-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px -12px rgba(219, 39, 119, 0.25);
    }
    .loopy-gallery-img {
        width: 82px;
        height: 82px;
        object-fit: contain;
        margin: 0 auto 6px auto;
        display: block;
    }
    .loopy-gallery-title {
        color: var(--pink-700);
        font: 700 12.5px 'Plus Jakarta Sans', sans-serif;
        margin-bottom: 3px;
    }
    .loopy-gallery-desc {
        color: var(--muted);
        font-size: 11.5px;
        line-height: 1.35;
    }

    .loopy-reaction-banner {
        display: flex;
        align-items: center;
        gap: 16px;
        background: linear-gradient(135deg, #ffffff 0%, #fff1f7 65%, #ffe4f1 100%);
        border: 1.5px solid rgba(244, 168, 204, 0.88);
        border-radius: 18px;
        padding: 14px 18px;
        margin-bottom: 14px;
        box-shadow: var(--shadow-card);
    }
    .loopy-reaction-img {
        width: 96px;
        height: 96px;
        object-fit: contain;
        flex-shrink: 0;
        filter: drop-shadow(0 8px 14px rgba(219, 39, 119, 0.16));
    }
    .loopy-reaction-badge {
        display: inline-block;
        background: rgba(236, 72, 153, 0.12);
        color: var(--pink-700);
        border: 1px solid rgba(236, 72, 153, 0.25);
        border-radius: 999px;
        padding: 3px 10px;
        font: 700 11px 'Plus Jakarta Sans', sans-serif;
        margin-bottom: 6px;
    }
    .loopy-reaction-text {
        color: var(--ink);
        font-size: 13.8px;
        font-weight: 500;
        line-height: 1.5;
    }

    .result-mascot {
        width: 84px;
        height: 84px;
        border-radius: 18px;
        object-fit: contain;
        padding: 4px;
        background: rgba(255, 255, 255, 0.88);
        border: 1.5px solid rgba(249, 168, 212, 0.85);
        box-shadow: 0 8px 18px -8px rgba(219, 39, 119, 0.24);
        flex-shrink: 0;
    }

    .loopy-floating-buddy {
        position: fixed;
        bottom: 16px;
        right: 20px;
        z-index: 999;
        display: flex;
        align-items: center;
        gap: 8px;
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(10px);
        border: 1.5px solid rgba(244, 168, 204, 0.9);
        border-radius: 999px;
        padding: 6px 14px 6px 8px;
        box-shadow: 0 12px 28px -10px rgba(219, 39, 119, 0.28);
        pointer-events: none;
    }
    .loopy-floating-buddy img {
        width: 44px;
        height: 44px;
        object-fit: contain;
    }
    .loopy-floating-label {
        color: var(--pink-700);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        line-height: 1.2;
    }
    .loopy-floating-sub {
        color: var(--muted);
        font-size: 11px;
    }

    @media (max-width: 960px) {
        .loopy-gallery-grid { grid-template-columns: repeat(2, 1fr); }
        .loopy-floating-buddy { display: none; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data, Asset & Model Loading (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat pipeline model...")
def load_model(model_path: str, modified_time: float):
    del modified_time
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_json(path_string: str, modified_time: float) -> dict:
    del modified_time
    with open(path_string, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_test_predictions(path_string: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    return pd.read_csv(path_string)


@st.cache_data(show_spinner=False)
def load_loopy_stickers(file_map: tuple[tuple[str, str, float], ...]) -> dict[str, str]:
    stickers: dict[str, str] = {}
    for key, path_str, _mtime in file_map:
        path = Path(path_str)
        if path.is_file():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            stickers[key] = f"data:image/png;base64,{b64}"
    return stickers


def fmt(value: float, decimals: int = 2) -> str:
    return f"{float(value):,.{decimals}f}"


def fmt_usd(value: float, decimals: int = 2) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(float(value)):,.{decimals}f}"


def extract_linear_params(pipeline: Any) -> dict[str, Any] | None:
    """Extract scaler and regression coefficients cleanly for explainability."""
    try:
        preprocessor = pipeline.named_steps["preprocessing"]
        regressor = pipeline.named_steps["regressor"]
        scaler = preprocessor.named_transformers_["scale_numeric"]
        coefs = np.asarray(regressor.coef_, dtype=float)
        if len(coefs) != len(FEATURE_ORDER):
            return None
        return {
            "intercept": float(regressor.intercept_),
            "coefs": dict(zip(FEATURE_ORDER, coefs.tolist())),
            "tenure_mean": float(scaler.mean_[0]),
            "tenure_scale": float(scaler.scale_[0]),
        }
    except Exception:
        return None


def validate_tenure(raw_tenure: Any) -> int:
    """Validate manual or slider tenure input strictly within 0-72 integer months."""
    if raw_tenure is None or (isinstance(raw_tenure, str) and not raw_tenure.strip()):
        raise ValueError("Lama berlangganan (tenure) tidak boleh kosong.")
    if isinstance(raw_tenure, bool):
        raise ValueError("Lama berlangganan (tenure) harus berupa angka bulat.")
    if isinstance(raw_tenure, float):
        if not raw_tenure.is_integer():
            raise ValueError("Lama berlangganan (tenure) harus berupa bilangan bulat (tanpa desimal).")
        value = int(raw_tenure)
    else:
        try:
            value = int(raw_tenure)
        except (TypeError, ValueError) as exc:
            raise ValueError("Lama berlangganan (tenure) harus berupa angka bulat yang valid.") from exc

    if not 0 <= value <= 72:
        raise ValueError(
            f"Nilai tenure ({value} bulan) di luar rentang valid. Masukkan angka antara 0 sampai 72 bulan."
        )
    return value


def predict_profile(
    pipeline: Any,
    tenure: Any,
    phone: bool,
    streaming: bool,
    internet: bool,
    paperless: bool,
) -> dict[str, Any]:
    """Validate inputs, predict MonthlyCharges, and attach domain guardrails."""
    valid_tenure = validate_tenure(tenure)

    effective_streaming = bool(streaming) if bool(internet) else False
    row = {
        "tenure": valid_tenure,
        "PhoneService": int(bool(phone)),
        "StreamingTV": int(effective_streaming),
        "InternetService": int(bool(internet)),
        "PaperlessBilling": int(bool(paperless)),
    }
    input_df = pd.DataFrame([row], columns=FEATURE_ORDER)
    raw_value = float(pipeline.predict(input_df)[0])
    if pd.isna(raw_value):
        raise ValueError("Model menghasilkan nilai yang tidak valid.")

    no_core_service = (row["PhoneService"] == 0) and (row["InternetService"] == 0)
    clamped_value = max(0.0, raw_value)

    warning_msg: str | None = None
    if raw_value < 0:
        warning_msg = (
            f"Kombinasi tanpa Layanan Telepon dan tanpa Layanan Internet berada di luar data latih "
            f"(biaya aktual terendah di data uji $18.80/bulan), sehingga regresi linier mengekstrapolasi "
            f"angka mentah <b>{fmt_usd(raw_value)}</b>. Estimasi praktis dibatasi ke <b>$0.00/bulan</b>."
        )
    elif no_core_service:
        warning_msg = (
            "Profil tanpa Layanan Telepon maupun Layanan Internet jarang/tidak muncul pada dataset "
            "pelanggan aktif, sehingga hasil estimasi merupakan ekstrapolasi model."
        )

    return {
        "raw_value": raw_value,
        "display_value": clamped_value,
        "was_clamped": raw_value < 0,
        "warning_msg": warning_msg,
        "row": row,
    }


def build_contribution_df(params: dict[str, Any], row: dict[str, int]) -> pd.DataFrame:
    """Compute per-feature dollar contribution for the selected customer profile."""
    tenure_scaled = (row["tenure"] - params["tenure_mean"]) / params["tenure_scale"]
    coefs = params["coefs"]
    items = [
        ("Layanan Internet", coefs["InternetService"] * row["InternetService"]),
        ("Layanan Telepon", coefs["PhoneService"] * row["PhoneService"]),
        ("Streaming TV", coefs["StreamingTV"] * row["StreamingTV"]),
        ("Tagihan Digital", coefs["PaperlessBilling"] * row["PaperlessBilling"]),
        ("Efek Lama Berlangganan", coefs["tenure"] * tenure_scaled),
    ]
    df = pd.DataFrame(items, columns=["Faktor", "Kontribusi"])
    df["Label"] = df["Kontribusi"].apply(lambda v: f"{'+' if v >= 0 else '-'}${abs(v):.2f}")
    df["Arah"] = df["Kontribusi"].apply(lambda v: "Positif" if v >= 0 else "Negatif")
    return df.sort_values("Kontribusi", ascending=False)


# -----------------------------------------------------------------------------
# Startup Checks & Session State
# -----------------------------------------------------------------------------
def check_artifacts() -> None:
    missing = [p for p in (MODEL_PATH, METADATA_PATH) if not p.is_file()]
    if missing:
        st.error("File model belum lengkap di folder `models/`.")
        for path in missing:
            st.code(str(path.relative_to(BASE_DIR)))
        st.stop()


check_artifacts()
try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    metadata = load_json(str(METADATA_PATH), METADATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error("Model gagal dimuat. Periksa file Joblib dan versi library.")
    st.exception(exc)
    st.stop()

predictions_df: pd.DataFrame | None = None
if PREDICTIONS_PATH.is_file():
    try:
        predictions_df = load_test_predictions(
            str(PREDICTIONS_PATH), PREDICTIONS_PATH.stat().st_mtime
        )
    except Exception:
        predictions_df = None

sticker_manifest = tuple(
    (k, str(p), p.stat().st_mtime)
    for k, p in LOOPY_FILES.items()
    if p.is_file()
)
loopy_stickers: dict[str, str] = load_loopy_stickers(sticker_manifest) if sticker_manifest else {}


def get_loopy_uri(mood: str) -> str:
    return loopy_stickers.get(mood) or loopy_stickers.get("happy") or loopy_stickers.get("idle") or ""

metric_values = metadata.get("metrics", {})
baseline_values = metadata.get("baseline_mean_predictor_metrics", {})
split_info = metadata.get("split", {})
versions = metadata.get("versions", {})
features = metadata.get("features", FEATURE_ORDER)
if list(features) != FEATURE_ORDER:
    st.error("Fitur pada metadata tidak sesuai dengan input aplikasi.")
    st.stop()

linear_params = extract_linear_params(model)
trained_sklearn = versions.get("scikit_learn")
version_mismatch = bool(trained_sklearn and trained_sklearn != sklearn.__version__)
train_rows = int(split_info.get("train_rows", 0))
test_rows = int(split_info.get("test_rows", 0))
total_rows = train_rows + test_rows

st.session_state.setdefault("active_page", "Overview")
st.session_state.setdefault("inp_tenure_manual", False)
st.session_state.setdefault("inp_tenure_slider", 24)
st.session_state.setdefault("inp_tenure_number", 24)
st.session_state.setdefault("inp_phone", True)
st.session_state.setdefault("inp_internet", True)
st.session_state.setdefault("inp_streaming", False)
st.session_state.setdefault("inp_paperless", True)
st.session_state.setdefault("history", [])
st.session_state.setdefault("loopy_poke_count", 0)
st.session_state.setdefault("loopy_last_action", "")


def poke_loopy() -> None:
    st.session_state["loopy_poke_count"] = int(st.session_state.get("loopy_poke_count", 0)) + 1
    st.session_state["loopy_last_action"] = "poked"


def compute_live_loopy_mood(
    active_page: str,
    *,
    prediction_error: str | None = None,
    pred_result: dict[str, Any] | None = None,
    manual_mode: bool = False,
    just_saved: bool = False,
) -> tuple[str, str, str, str]:
    """Return (mood_key, badge_label, anim_class, speech_message) reacting live to user actions."""
    if active_page == "Prediksi":
        if prediction_error is not None or pred_result is None:
            return (
                "shocked",
                "Mood Loopy · Panik Validasi 💦",
                "loopy-wiggle",
                "Waduh! Lama berlangganan harus antara 0 sampai 72 bulan ya, jangan bikin Loopy panik dong~ 💦",
            )
        val = float(pred_result["display_value"])
        row = pred_result["row"]
        tenure_val = int(row["tenure"])
        if pred_result.get("warning_msg"):
            return (
                "shocked",
                "Mood Loopy · Bingung Ekstrapolasi 😅",
                "loopy-wiggle",
                "Eh, Layanan Telepon dan Internet dua-duanya mati? Loopy bingung hitung tagihan kalau semua layanan utama nonaktif~ 😅",
            )
        if just_saved:
            return (
                "excited",
                "Mood Loopy · Skenario Tersimpan 💖",
                "loopy-bounce",
                f"Yeay! Skenario {fmt_usd(val)}/bulan sudah Loopy catat rapi ke tabel perbandingan di bawah ya~ ✨",
            )
        if manual_mode:
            return (
                "thinking",
                "Mood Loopy · Cek Angka Manual 🤓",
                "loopy-float",
                f"Mode ketik manual aktif! Loopy lagi teliti cek lama berlangganan {tenure_val} bulan — estimasinya {fmt_usd(val)}/bulan.",
            )
        if val < 35.0:
            return (
                "chill",
                "Mood Loopy · Santai Hemat 🧋",
                "loopy-sway",
                f"Wah, hemat banget cuma {fmt_usd(val)}/bulan! Dompet aman, Loopy ikutan santai sambil minum boba stroberi~ 🧋🌸",
            )
        if val >= 85.0:
            return (
                "excited",
                "Mood Loopy · Sultan Excited ✨",
                "loopy-bounce",
                f"Wih, paket lengkap vibes sultan ({fmt_usd(val)}/bulan)! Semua fasilitas maksimal, Loopy ikutan happy! ✨💖",
            )
        if row.get("StreamingTV") == 1:
            return (
                "excited",
                "Mood Loopy · Nonton Streaming 📺",
                "loopy-bounce",
                f"Asyik ada Streaming TV! Estimasi {fmt_usd(val)}/bulan — nanti kita marathon tontonan bareng Loopy ya~ 🍓",
            )
        if tenure_val >= 60:
            return (
                "happy",
                "Mood Loopy · Pelanggan Setia 🎀",
                "loopy-bounce",
                f"Wah pelanggan setia banget, sudah {tenure_val} bulan! Estimasi bulananmu sekitar {fmt_usd(val)}/bulan~ 🌸",
            )
        return (
            "happy",
            "Mood Loopy · Ceria Standar 🌸",
            "loopy-float",
            f"Pas banget nih kombinasi layanannya! Estimasi tagihanmu {fmt_usd(val)}/bulan, coba geser slider untuk lihat reaksi Loopy lainnya~",
        )

    if active_page == "Model":
        return (
            "thinking",
            "Mood Loopy · Professor Analisis 🤓",
            "loopy-float",
            "Hmm... Loopy lagi pakai kacamata buat ngecek R² 84.84%, MAE, RMSE, dan pengaruh 5 fitur di sini! 🌸",
        )

    # Overview page
    poke_count = int(st.session_state.get("loopy_poke_count", 0))
    if poke_count > 0:
        mood, line = LOOPY_POKE_LINES[(poke_count - 1) % len(LOOPY_POKE_LINES)]
        anim = "loopy-bounce" if mood in ("excited", "happy") else "loopy-sway" if mood == "chill" else "loopy-float"
        return (mood, f"Mood Loopy · Disapa {poke_count}x 💖", anim, line)
    return (
        "happy",
        "Mood Loopy · Siap Menemani 🌸",
        "loopy-float",
        "Hai! Aku Loopy 🌸 Coba ubah-ubah pilihan di menu Prediksi Biaya biar aku bereaksi langsung mengikuti apa yang kamu pilih!",
    )


def set_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def sync_internet_dependency() -> None:
    if not st.session_state.get("inp_internet", False):
        st.session_state["inp_streaming"] = False


def sync_tenure_mode() -> None:
    """Keep slider and manual number input in sync safely when toggling modes."""
    if st.session_state.get("inp_tenure_manual", False):
        st.session_state["inp_tenure_number"] = int(st.session_state.get("inp_tenure_slider", 24))
    else:
        raw_num = st.session_state.get("inp_tenure_number", 24)
        if raw_num is None:
            st.session_state["inp_tenure_slider"] = 24
        else:
            st.session_state["inp_tenure_slider"] = max(0, min(72, int(raw_num)))


def apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["inp_tenure_slider"] = preset["tenure"]
    st.session_state["inp_tenure_number"] = preset["tenure"]
    st.session_state["inp_phone"] = preset["phone"]
    st.session_state["inp_internet"] = preset["internet"]
    st.session_state["inp_streaming"] = preset["streaming"]
    st.session_state["inp_paperless"] = preset["paperless"]


# -----------------------------------------------------------------------------
# Shared UI Helpers
# -----------------------------------------------------------------------------
def render_heading(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-kicker'>{kicker}</div>"
        f"<div class='page-title'>{title}</div>"
        f"<div class='page-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def render_section(label: str) -> None:
    st.markdown(f"<div class='section-label'>{label}</div>", unsafe_allow_html=True)


def render_metric_strip(metrics: dict[str, float]) -> None:
    cards = [
        ("MAE", fmt_usd(metrics.get("MAE", 0), 2), "Rata-rata selisih prediksi dari aktual · makin kecil makin baik"),
        ("RMSE", fmt_usd(metrics.get("RMSE", 0), 2), "Memberi penalti lebih besar pada kesalahan prediksi ekstrem"),
        ("Skor R²", f"{float(metrics.get('R2', 0)) * 100:.2f}%", "Proporsi variasi biaya bulanan yang dijelaskan model"),
    ]
    html = "".join(
        f"<div class='metric-card'><div class='metric-name'>{name}</div>"
        f"<div class='metric-number'>{val}</div><div class='metric-hint'>{hint}</div></div>"
        for name, val, hint in cards
    )
    st.markdown(f"<div class='metric-grid'>{html}</div>", unsafe_allow_html=True)

def render_living_loopy_stage(
    *,
    mood: str,
    badge: str,
    message: str,
    height: int = 232,
    stage_id: str = "loopy_main",
) -> None:
    """Render a truly interactive, living HTML5/JS Loopy companion inside Streamlit."""
    if not loopy_stickers:
        return

    payload = json.dumps(
        {
            "stickers": loopy_stickers,
            "initialMood": mood,
            "initialBadge": badge,
            "initialMessage": message,
            "stageId": stage_id,
        }
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@700;800&display=swap');
      * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; }}
      html, body {{
        background: transparent;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        overflow: hidden;
      }}
      .stage {{
        position: relative;
        display: flex;
        align-items: center;
        gap: 14px;
        width: 100%;
        min-height: 175px;
        padding: 14px 16px;
        border-radius: 20px;
        background: linear-gradient(135deg, #ffffff 0%, #fff0f7 58%, #ffe1ef 100%);
        border: 1.5px solid rgba(244, 168, 204, 0.92);
        box-shadow: 0 10px 26px -14px rgba(219, 39, 119, 0.28);
        overflow: hidden;
      }}
      .stage::before {{
        content: '';
        position: absolute;
        width: 210px;
        height: 210px;
        right: -50px;
        top: -70px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(244, 114, 182, 0.16) 0%, transparent 70%);
        pointer-events: none;
      }}
      .avatar-zone {{
        position: relative;
        width: 112px;
        height: 124px;
        flex-shrink: 0;
        display: grid;
        place-items: center;
        cursor: pointer;
        perspective: 500px;
      }}
      .ground-shadow {{
        position: absolute;
        bottom: 12px;
        width: 68px;
        height: 12px;
        border-radius: 50%;
        background: radial-gradient(ellipse, rgba(219, 39, 119, 0.22) 0%, transparent 72%);
        transition: transform 0.18s ease, opacity 0.18s ease;
        pointer-events: none;
      }}
      .loopy-wrap {{
        position: relative;
        width: 104px;
        height: 104px;
        margin-bottom: 8px;
        transform-origin: center bottom;
        will-change: transform;
        filter: drop-shadow(0 8px 14px rgba(219, 39, 119, 0.18));
      }}
      .loopy-img {{
        width: 100%;
        height: 100%;
        object-fit: contain;
        pointer-events: none;
        display: block;
      }}
      .tap-hint {{
        position: absolute;
        bottom: -2px;
        left: 50%;
        transform: translateX(-50%);
        background: rgba(255, 255, 255, 0.92);
        color: #be185d;
        border: 1px solid rgba(244, 168, 204, 0.85);
        border-radius: 999px;
        padding: 2px 8px;
        font-size: 10px;
        font-weight: 700;
        white-space: nowrap;
        box-shadow: 0 4px 10px -4px rgba(219, 39, 119, 0.25);
        pointer-events: none;
      }}
      .content {{
        flex: 1;
        min-width: 0;
        position: relative;
        z-index: 2;
      }}
      .top-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        flex-wrap: wrap;
        margin-bottom: 6px;
      }}
      .badge {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(236, 72, 153, 0.12);
        color: #be185d;
        border: 1px solid rgba(236, 72, 153, 0.25);
        border-radius: 999px;
        padding: 3px 9px;
        font: 700 10.8px 'Plus Jakarta Sans', sans-serif;
        max-width: 100%;
      }}
      .live-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #ec4899;
        box-shadow: 0 0 0 3px rgba(236, 72, 153, 0.22);
        animation: pulseDot 1.6s infinite;
      }}
      @keyframes pulseDot {{
        0%, 100% {{ transform: scale(1); opacity: 1; }}
        50% {{ transform: scale(1.25); opacity: 0.7; }}
      }}
      .happiness {{
        color: #9d174d;
        font-size: 11px;
        font-weight: 600;
        opacity: 0.85;
      }}
      .bubble {{
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid rgba(244, 180, 208, 0.85);
        border-radius: 12px;
        padding: 8px 11px;
        color: #3b192b;
        font-size: 12px;
        line-height: 1.4;
        font-weight: 500;
        box-shadow: 0 4px 14px -8px rgba(88, 28, 58, 0.14);
        margin-bottom: 8px;
        transition: transform 0.2s ease;
      }}
      .bubble.pop {{
        transform: scale(1.02);
      }}
      .actions {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
      }}
      .act-btn {{
        appearance: none;
        border: 1px solid rgba(244, 168, 204, 0.9);
        background: rgba(255, 255, 255, 0.92);
        color: #9d174d;
        border-radius: 999px;
        padding: 4px 9px;
        font: 600 11px 'Plus Jakarta Sans', sans-serif;
        cursor: pointer;
        transition: all 0.15s ease;
      }}
      .act-btn:hover {{
        background: linear-gradient(135deg, #ec4899 0%, #f472b6 100%);
        color: #ffffff;
        border-color: #ec4899;
        transform: translateY(-1px);
      }}
      .act-btn:active {{
        transform: scale(0.95);
      }}
      .particle {{
        position: absolute;
        font-size: 16px;
        pointer-events: none;
        z-index: 10;
        will-change: transform, opacity;
      }}
      @media (max-width: 340px) {{
        .stage {{ flex-direction: column; text-align: center; padding: 10px; height: auto; }}
        .top-row, .actions {{ justify-content: center; }}
      }}
    </style>
    </head>
    <body>
      <div class="stage" id="stage">
        <div class="avatar-zone" id="avatarZone" title="Klik atau elus Loopy!">
          <div class="ground-shadow" id="shadow"></div>
          <div class="loopy-wrap" id="loopyWrap">
            <img class="loopy-img" id="loopyImg" alt="Loopy Interaktif" />
          </div>
          <div class="tap-hint">Klik / Elus ✨</div>
        </div>
        <div class="content">
          <div class="top-row">
            <div class="badge"><span class="live-dot"></span><span id="badgeText"></span></div>
            <div class="happiness" id="happyText">Energi Loopy: 💖 100%</div>
          </div>
          <div class="bubble" id="bubbleText"></div>
          <div class="actions">
            <button class="act-btn" data-act="wave">👋 Sapa</button>
            <button class="act-btn" data-act="boba">🧋 Boba</button>
            <button class="act-btn" data-act="cheer">✨ Semangat</button>
            <button class="act-btn" data-act="surprise">😲 Kagetin</button>
            <button class="act-btn" data-act="reset">🔄 Reset</button>
          </div>
        </div>
      </div>

      <script>
        const DATA = {payload};
        const stickers = DATA.stickers || {{}};
        const imgEl = document.getElementById('loopyImg');
        const wrapEl = document.getElementById('loopyWrap');
        const shadowEl = document.getElementById('shadow');
        const badgeEl = document.getElementById('badgeText');
        const bubbleEl = document.getElementById('bubbleText');
        const happyEl = document.getElementById('happyText');
        const stageEl = document.getElementById('stage');
        const avatarZone = document.getElementById('avatarZone');

        let currentMood = DATA.initialMood || 'happy';
        let targetTiltX = 0, targetTiltY = 0;
        let curTiltX = 0, curTiltY = 0;
        let jumpOffset = 0, jumpVel = 0;
        let wiggleEnergy = (currentMood === 'shocked') ? 1.0 : 0.0;
        let clickTimes = [];
        let petMoves = 0;
        let lastPetTime = 0;
        let loveScore = 100;

        function setMood(mood, badge, msg) {{
          currentMood = mood;
          imgEl.src = stickers[mood] || stickers.happy || stickers.idle || '';
          badgeEl.textContent = badge;
          bubbleEl.textContent = msg;
          bubbleEl.classList.remove('pop');
          void bubbleEl.offsetWidth;
          bubbleEl.classList.add('pop');
        }}

        setMood(DATA.initialMood, DATA.initialBadge, DATA.initialMessage);

        function spawnParticles(emojis, count = 8, originX = 80, originY = 75) {{
          for (let i = 0; i < count; i++) {{
            const p = document.createElement('div');
            p.className = 'particle';
            p.textContent = emojis[Math.floor(Math.random() * emojis.length)];
            stageEl.appendChild(p);
            const angle = -Math.PI/2 + (Math.random() - 0.5) * 2.1;
            const speed = 1.6 + Math.random() * 2.8;
            let x = originX + (Math.random() - 0.5) * 34;
            let y = originY + (Math.random() - 0.5) * 20;
            let vx = Math.cos(angle) * speed;
            let vy = Math.sin(angle) * speed - 1.2;
            let life = 1.0;
            const step = () => {{
              x += vx;
              y += vy;
              vy += 0.07;
              life -= 0.024;
              p.style.transform = `translate(${{x}}px, ${{y}}px) scale(${{0.6 + life * 0.6}})`;
              p.style.opacity = Math.max(0, life);
              if (life > 0) requestAnimationFrame(step);
              else p.remove();
            }};
            requestAnimationFrame(step);
          }}
        }}

        function triggerJump(power = 11.5) {{
          jumpVel = power;
        }}

        function handleAction(act) {{
          loveScore = Math.min(999, loveScore + 5);
          happyEl.textContent = `Energi Loopy: 💖 ${{loveScore}}%`;
          if (act === 'wave') {{
            wiggleEnergy = 0;
            triggerJump(11);
            setMood('happy', 'Loopy Live · Menyapa Balik 🌸', 'Hai hai! Seneng banget disapa kamu, yuk lanjut simulasi tagihan Telco bareng aku~ 🌸');
            spawnParticles(['🌸', '✨', '💖'], 10);
          }} else if (act === 'boba') {{
            wiggleEnergy = 0;
            triggerJump(7.5);
            setMood('chill', 'Loopy Live · Minum Boba 🧋', 'Mmm nyam nyam~ Makasih boba stroberinya! Loopy jadi makin santai dan fokus nih 🧋🍓');
            spawnParticles(['🧋', '🍓', '💖'], 10);
          }} else if (act === 'cheer') {{
            wiggleEnergy = 0;
            triggerJump(13.5);
            setMood('excited', 'Loopy Live · Super Semangat ✨', 'Yeayyy!! Kamu pasti bisa presentasi Praktikum 10.6 dengan nilai maksimal! Semangat! ✨💖');
            spawnParticles(['✨', '💖', '🎀', '🌟'], 12);
          }} else if (act === 'surprise') {{
            wiggleEnergy = 1.6;
            triggerJump(9);
            setMood('shocked', 'Loopy Live · Kaget Lucu 💦', 'WAAA!! Kaget tauu! Jantung Loopy hampir copot, jangan dikagetin mendadak dong~ 😆💦');
            spawnParticles(['💦', '❗', '🌸'], 9);
          }} else {{
            wiggleEnergy = (DATA.initialMood === 'shocked') ? 1.0 : 0.0;
            triggerJump(6.5);
            setMood(DATA.initialMood, DATA.initialBadge, DATA.initialMessage);
            spawnParticles(['🌸', '✨'], 6);
          }}
        }}

        document.querySelectorAll('.act-btn').forEach(btn => {{
          btn.addEventListener('click', () => handleAction(btn.dataset.act));
        }});

        // Direct click & tickle detection on Loopy
        const clickReplies = [
          ['happy', 'Loopy Live · Senyum Manis 🌸', 'Hehe halo! Mau coba preset Paket Hemat atau Paket Lengkap hari ini? 🌸'],
          ['excited', 'Loopy Live · Loncat Gembira ✨', 'Boing! Loopy siap ngikutin setiap angka yang kamu ubah di sebelah kiri~ ✨'],
          ['thinking', 'Loopy Live · Tips Model 🤓', 'Fun fact: fitur Layanan Internet nambah estimasi sekitar +$48.31/bulan lho! 🤓'],
          ['chill', 'Loopy Live · Santai Dulu 🧋', 'Jangan lupa istirahat ya, Loopy temenin sambil minum boba stroberi~ 🧋'],
        ];
        let clickIdx = 0;

        avatarZone.addEventListener('click', () => {{
          const now = Date.now();
          clickTimes = clickTimes.filter(t => now - t < 1100);
          clickTimes.push(now);
          if (clickTimes.length >= 3) {{
            wiggleEnergy = 1.8;
            triggerJump(10.5);
            setMood('shocked', 'Loopy Live · Kegelian 😆💦', 'Hihi geli tauu! Jangan dicolek cepat-cepat dong, Loopy jadi panik lucu~ 😆💦');
            spawnParticles(['💦', '😆', '💖'], 12);
            clickTimes = [];
            return;
          }}
          const [m, b, msg] = clickReplies[clickIdx % clickReplies.length];
          clickIdx++;
          loveScore = Math.min(999, loveScore + 3);
          happyEl.textContent = `Energi Loopy: 💖 ${{loveScore}}%`;
          wiggleEnergy = 0;
          triggerJump(12);
          setMood(m, b, msg);
          spawnParticles(['💖', '🌸', '✨'], 10);
        }});

        // Petting detection (rubbing mouse over Loopy)
        avatarZone.addEventListener('mousemove', () => {{
          const now = Date.now();
          if (now - lastPetTime > 40) {{
            petMoves++;
            lastPetTime = now;
            if (petMoves > 22) {{
              petMoves = 0;
              loveScore = Math.min(999, loveScore + 8);
              happyEl.textContent = `Energi Loopy: 💖 ${{loveScore}}%`;
              setMood('chill', 'Loopy Live · Dielus Nyaman 🧋💖', 'Enak banget dielus~ Loopy jadi makin sayang dan semangat bantuin kamu! 🧋💖');
              spawnParticles(['💖', '💕', '🌸'], 9);
            }}
          }}
        }});

        // Smooth cursor tracking (local + parent document if accessible)
        function updateCursor(clientX, clientY, refW, refH) {{
          const nx = Math.max(-1, Math.min(1, (clientX / Math.max(1, refW)) * 2 - 1));
          const ny = Math.max(-1, Math.min(1, (clientY / Math.max(1, refH)) * 2 - 1));
          targetTiltY = nx * 16;
          targetTiltX = -ny * 10;
        }}
        window.addEventListener('mousemove', (e) => updateCursor(e.clientX, e.clientY, window.innerWidth, window.innerHeight));
        try {{
          window.parent.document.addEventListener('mousemove', (e) => {{
            updateCursor(e.clientX, e.clientY, window.parent.innerWidth, window.parent.innerHeight);
          }}, {{ passive: true }});
        }} catch (_err) {{}}

        // Autonomous idle hop every 6.5s so Loopy always feels alive
        setInterval(() => {{
          if (jumpOffset < 1 && Math.abs(jumpVel) < 0.2) {{
            triggerJump(5.8);
            spawnParticles(['✨', '🌸'], 2, 75, 55);
          }}
        }}, 6500);

        // 60fps spring & breathing animation loop
        let t = 0;
        function animate() {{
          t += 0.045;
          curTiltX += (targetTiltX - curTiltX) * 0.10;
          curTiltY += (targetTiltY - curTiltY) * 0.10;

          // Jump physics
          jumpOffset += jumpVel;
          if (jumpOffset > 0 || jumpVel > 0) {{
            jumpVel -= 0.78;
          }}
          if (jumpOffset < 0) {{
            jumpOffset = 0;
            jumpVel = 0;
          }}

          // Decay wiggle smoothly unless shocked default
          if (currentMood !== 'shocked' && wiggleEnergy > 0) {{
            wiggleEnergy = Math.max(0, wiggleEnergy - 0.02);
          }} else if (currentMood === 'shocked' && wiggleEnergy < 0.65) {{
            wiggleEnergy = 0.65;
          }}

          const breatheY = Math.sin(t) * 2.4;
          const scaleX = 1 + Math.sin(t) * 0.022 - (jumpOffset * 0.004);
          const scaleY = 1 - Math.sin(t) * 0.022 + (jumpOffset * 0.006);
          const wiggleRot = Math.sin(t * 7.5) * 6.5 * wiggleEnergy;
          const idleSway = Math.sin(t * 0.65) * 2.5;

          wrapEl.style.transform =
            `translateY(${{-jumpOffset + breatheY}}px) ` +
            `rotateX(${{curTiltX.toFixed(2)}}deg) ` +
            `rotateY(${{curTiltY.toFixed(2)}}deg) ` +
            `rotateZ(${{(idleSway + wiggleRot).toFixed(2)}}deg) ` +
            `scale(${{scaleX.toFixed(3)}}, ${{scaleY.toFixed(3)}})`;

          const shScale = Math.max(0.55, 1 - jumpOffset * 0.015);
          shadowEl.style.transform = `scale(${{shScale.toFixed(2)}})`;
          shadowEl.style.opacity = Math.max(0.25, shScale);

          requestAnimationFrame(animate);
        }}
        requestAnimationFrame(animate);
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)



# Pre-evaluate current prediction mood so Sidebar Loopy stays 100% synced
def get_sidebar_loopy_state() -> tuple[str, str, str, str]:
    cur_page = st.session_state["active_page"]
    if cur_page == "Prediksi":
        m_mode = bool(st.session_state.get("inp_tenure_manual", False))
        t_in = (
            st.session_state.get("inp_tenure_number", 24)
            if m_mode
            else st.session_state.get("inp_tenure_slider", 24)
        )
        try:
            res = predict_profile(
                model,
                tenure=t_in,
                phone=bool(st.session_state.get("inp_phone", True)),
                streaming=bool(st.session_state.get("inp_streaming", False)),
                internet=bool(st.session_state.get("inp_internet", True)),
                paperless=bool(st.session_state.get("inp_paperless", True)),
            )
            return compute_live_loopy_mood(cur_page, pred_result=res, manual_mode=m_mode)
        except Exception as exc:
            return compute_live_loopy_mood(cur_page, prediction_error=str(exc), manual_mode=m_mode)
    return compute_live_loopy_mood(cur_page)


# -----------------------------------------------------------------------------
# Sidebar Navigation (Soft Pink Pill Buttons + Live Interactive Loopy Companion)
# -----------------------------------------------------------------------------
side_mood, side_badge, side_anim, side_msg = get_sidebar_loopy_state()
side_loopy_uri = get_loopy_uri(side_mood)
brand_idle_uri = get_loopy_uri("idle")

with st.sidebar:
    if brand_idle_uri:
        brand_visual = f"<img class='brand-avatar' src='{brand_idle_uri}' alt='Loopy Pink'>"
    else:
        brand_visual = "<div class='brand-icon'>TC</div>"

    st.markdown(
        "<div class='brand-box'>"
        f"{brand_visual}"
        "<div><div class='brand-name'>Telco Charge</div>"
        "<div class='brand-sub'>Edisi Loopy Soft Pink 🌸</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='side-section'>Navigasi</div>", unsafe_allow_html=True)

    nav_items = [
        ("Overview", "🌸 Ringkasan"),
        ("Prediksi", "💖 Prediksi Biaya"),
        ("Model", "🤓 Analisis Model"),
    ]
    for key, label in nav_items:
        is_active = st.session_state["active_page"] == key
        st.button(
            label,
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=set_page,
            args=(key,),
        )

    if side_loopy_uri:
        st.markdown(
            "<div class='side-loopy-card'>"
            f"<img class='side-loopy-img {side_anim}' src='{side_loopy_uri}' alt='Teman Loopy'>"
            f"<div class='side-loopy-mood'>{side_badge}</div>"
            f"<div class='side-loopy-bubble'>{side_msg}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            "Sapa Loopy 🌸",
            key="btn_poke_loopy",
            type="secondary",
            width="stretch",
            on_click=poke_loopy,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='side-status'><span class='status-dot'></span> Model Regresi Siap</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.caption(f"{metadata.get('algorithm', 'Linear Regression')} · {len(features)} fitur")
    if version_mismatch:
        st.warning(
            f"Versi scikit-learn berbeda: training {trained_sklearn}, runtime {sklearn.__version__}."
        )
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.caption("Praktikum 10.6 · Regresi")


page = st.session_state["active_page"]

# -----------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# -----------------------------------------------------------------------------
if page == "Overview":
    render_heading(
        "01 · Ringkasan",
        "Proyeksi Biaya Bulanan Pelanggan",
        "Perkirakan MonthlyCharges secara instan dan transparan berdasarkan lama berlangganan serta kombinasi layanan aktif.",
    )

    r2_pct = float(metric_values.get("R2", 0)) * 100
    base_mae = float(baseline_values.get("MAE", 0))
    model_mae = float(metric_values.get("MAE", 0))
    mae_improve = (1 - model_mae / base_mae) * 100 if base_mae > 0 else 0.0

    hero_uri = get_loopy_uri(side_mood if st.session_state.get("loopy_poke_count", 0) > 0 else "happy")
    hero_anim = side_anim if st.session_state.get("loopy_poke_count", 0) > 0 else "loopy-float"
    mascot_block = (
        f"<div class='hero-mascot-wrap'><img class='hero-mascot {hero_anim}' src='{hero_uri}' alt='Loopy Ceria'></div>"
        if hero_uri
        else ""
    )

    st.markdown(
        "<div class='hero-card'>"
        "<div>"
        "<div class='hero-badge'>Linear Regression · Dataset Telco</div>"
        "<div class='hero-title'>Estimasi biaya yang lembut, jelas, dan mudah dipahami.</div>"
        "<p class='hero-copy'>Atur profil layanan pelanggan untuk melihat estimasi tagihan bulanan "
        "beserta rincian kontribusi setiap layanan terhadap total biaya.</p>"
        "</div>"
        "<div class='hero-stat-box'>"
        "<div class='hero-stat-label'>Akurasi Penjelasan (R²)</div>"
        f"<div class='hero-stat-value'>{r2_pct:.2f}%</div>"
        f"<div class='hero-stat-note'>MAE {mae_improve:.1f}% lebih rendah dibanding baseline rata-rata pada {test_rows:,} data uji.</div>"
        "</div>"
        f"{mascot_block}"
        "</div>",
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.15, 1.0, 2.2])
    with cta1:
        st.button(
            "Mulai Prediksi Sekarang →",
            type="primary",
            width="stretch",
            on_click=set_page,
            args=("Prediksi",),
        )
    with cta2:
        st.button(
            "Lihat Analisis Model",
            type="secondary",
            width="stretch",
            on_click=set_page,
            args=("Model",),
        )

    render_section("Main & Sapa Loopy Langsung")
    render_living_loopy_stage(
        mood=side_mood,
        badge=side_badge,
        message=side_msg + " Coba gerakkan kursor, klik, atau elus Loopy langsung di sini!",
        height=248,
        stage_id="loopy_overview",
    )

    render_section("Ekspresi Interaktif Loopy di Aplikasi Ini")
    gallery_items = [
        ("chill", "Santai Hemat 🧋", "Muncul saat tagihan hemat di bawah $35/bulan"),
        ("happy", "Ceria Standar 🌸", "Menemani saat profil layanan seimbang"),
        ("excited", "Sultan Excited ✨", "Sorak gembira saat paket lengkap atau Streaming aktif"),
        ("thinking", "Mode Analisis 🤓", "Pakai kacamata saat input manual & bedah model"),
        ("shocked", "Panik Validasi 💦", "Kaget lucu saat input di luar 0–72 bln atau semua mati"),
    ]
    gallery_html = "".join(
        f"<div class='loopy-gallery-card'>"
        f"<img class='loopy-gallery-img' src='{get_loopy_uri(mkey)}' alt='{title}'>"
        f"<div class='loopy-gallery-title'>{title}</div>"
        f"<div class='loopy-gallery-desc'>{desc}</div>"
        f"</div>"
        for mkey, title, desc in gallery_items
        if get_loopy_uri(mkey)
    )
    if gallery_html:
        st.markdown(f"<div class='loopy-gallery-grid'>{gallery_html}</div>", unsafe_allow_html=True)

    render_section("Kinerja Model pada Data Uji")
    render_metric_strip(metric_values)

    render_section("Ringkasan Dataset")
    st.markdown(
        "<div class='data-rail'>"
        f"<div class='rail-item'><div class='rail-label'>Total Data</div><div class='rail-value'>{total_rows:,}</div></div>"
        f"<div class='rail-item'><div class='rail-label'>Data Latih (80%)</div><div class='rail-value'>{train_rows:,}</div></div>"
        f"<div class='rail-item'><div class='rail-label'>Data Uji (20%)</div><div class='rail-value'>{test_rows:,}</div></div>"
        f"<div class='rail-item'><div class='rail-label'>Fitur Prediktor</div><div class='rail-value'>{len(features)} fitur</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    render_section("Cara Kerja Aplikasi")
    c1, c2, c3 = st.columns(3, gap="medium")
    steps = [
        (c1, "01", "Atur Profil Layanan", "Pilih skenario cepat atau sesuaikan lama berlangganan dan 4 layanan utama."),
        (c2, "02", "Proses Pipeline Otomatis", "Tenure distandardisasi lalu diproses oleh model Linear Regression terlatih."),
        (c3, "03", "Hasil & Faktor Penentu", "Lihat estimasi biaya bulanan dalam USD beserta kontribusi tiap layanan."),
    ]
    for col, num, title, desc in steps:
        with col:
            st.markdown(
                f"<div class='glass-panel'>"
                f"<div class='step-row'><span class='step-badge'>{num}</span>"
                f"<span class='step-title'>{title}</span></div>"
                f"<div class='step-desc'>{desc}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# PAGE 2: PREDIKSI (Live-Reactive, Dual Tenure Mode, Domain-Safe, Explainable)
# -----------------------------------------------------------------------------
elif page == "Prediksi":
    render_heading(
        "02 · Prediksi Biaya",
        "Simulasi Profil Pelanggan",
        "Ubah lama berlangganan atau aktifkan layanan di sebelah kiri — estimasi dan rincian faktor biaya diperbarui otomatis.",
    )

    render_section("Skenario Cepat (Preset)")
    pcols = st.columns(len(PRESETS), gap="small")
    for col, (name, cfg) in zip(pcols, PRESETS.items()):
        with col:
            st.button(
                f"{name} · {cfg['desc']}",
                key=f"preset_{name}",
                type="secondary",
                width="stretch",
                on_click=apply_preset,
                args=(name,),
            )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.02, 0.98], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Profil & Layanan Pelanggan")
            st.caption("Semua input mengikuti rentang dan encoding data training (`Tidak = 0`, `Ya = 1`).")

            manual_mode = st.toggle(
                "Input angka manual untuk Lama Berlangganan",
                key="inp_tenure_manual",
                on_change=sync_tenure_mode,
                help="Aktifkan untuk mengetik angka bebas (termasuk uji validasi seperti -1 atau 73).",
            )

            if manual_mode:
                tenure_input: Any = st.number_input(
                    "Lama Berlangganan (`tenure`, bulan)",
                    step=1,
                    key="inp_tenure_number",
                    help="Rentang valid 0–72 bulan. Nilai di luar rentang akan ditolak otomatis.",
                )
            else:
                tenure_input = st.slider(
                    "Lama Berlangganan (`tenure`)",
                    min_value=0,
                    max_value=72,
                    step=1,
                    format="%d bulan",
                    key="inp_tenure_slider",
                    help="Rentang 0–72 bulan sesuai data pelanggan pada dataset Telco.",
                )

            st.divider()
            st.markdown("**Pilihan Layanan Aktif**")
            t1, t2 = st.columns(2)
            with t1:
                phone = st.toggle(
                    "Layanan Telepon",
                    key="inp_phone",
                    help="Kolom dataset: PhoneService",
                )
                internet = st.toggle(
                    "Layanan Internet",
                    key="inp_internet",
                    on_change=sync_internet_dependency,
                    help="Kolom dataset: InternetService",
                )
            with t2:
                streaming_disabled = not bool(st.session_state["inp_internet"])
                streaming = st.toggle(
                    "Streaming TV",
                    key="inp_streaming",
                    disabled=streaming_disabled,
                    help="Kolom dataset: StreamingTV (memerlukan Layanan Internet aktif)",
                )
                if streaming_disabled:
                    st.caption("Streaming TV dinonaktifkan karena Layanan Internet tidak aktif.")

                paperless = st.toggle(
                    "Tagihan Digital (Paperless)",
                    key="inp_paperless",
                    help="Kolom dataset: PaperlessBilling",
                )

            result: dict[str, Any] | None = None
            prediction_error: str | None = None
            try:
                result = predict_profile(
                    model,
                    tenure=tenure_input,
                    phone=bool(phone),
                    streaming=bool(streaming),
                    internet=bool(internet),
                    paperless=bool(paperless),
                )
            except ValueError as exc:
                prediction_error = str(exc)
            except Exception as exc:
                prediction_error = f"Terjadi kesalahan saat menghitung prediksi: {exc}"

            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            save_clicked = st.button(
                "Simpan Skenario ke Perbandingan",
                type="primary",
                width="stretch",
                disabled=prediction_error is not None,
            )

    if save_clicked and result is not None:
        entry = {
            "Tenure (bln)": int(result["row"]["tenure"]),
            "Telepon": "Ya" if phone else "Tidak",
            "Internet": "Ya" if internet else "Tidak",
            "Streaming TV": "Ya" if (streaming and internet) else "Tidak",
            "Paperless": "Ya" if paperless else "Tidak",
            "Estimasi ($/bln)": round(result["display_value"], 2),
        }
        st.session_state["history"] = [entry] + st.session_state["history"][:5]

    live_mood, live_badge, live_anim, live_msg = compute_live_loopy_mood(
        "Prediksi",
        prediction_error=prediction_error,
        pred_result=result,
        manual_mode=bool(manual_mode),
        just_saved=bool(save_clicked and result is not None),
    )
    live_loopy_uri = get_loopy_uri(live_mood)

    with right:
        render_living_loopy_stage(
            mood=live_mood,
            badge=live_badge,
            message=live_msg,
            height=288,
            stage_id="loopy_prediksi",
        )

        if prediction_error is not None or result is None:
            st.markdown(
                "<div class='notice-red'>"
                "<b>Input Ditolak — Validasi Gagal</b><br>"
                f"{prediction_error}<br><br>"
                "Silakan masukkan angka bulat antara <b>0 hingga 72 bulan</b> (atau matikan mode input manual untuk kembali memakai slider)."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            valid_tenure = int(result["row"]["tenure"])
            pills_data = [
                (f"Tenure: {valid_tenure} bln", True),
                (f"Telepon: {'Ya' if phone else 'Tidak'}", bool(phone)),
                (f"Internet: {'Ya' if internet else 'Tidak'}", bool(internet)),
                (f"Streaming TV: {'Ya' if (streaming and internet) else 'Tidak'}", bool(streaming and internet)),
                (f"Paperless: {'Ya' if paperless else 'Tidak'}", bool(paperless)),
            ]
            pills_html = "".join(
                f"<span class='info-pill {'' if active else 'info-pill-off'}'>{text}</span>"
                for text, active in pills_data
            )
            idle_uri = get_loopy_uri("idle")
            result_avatar = (
                f"<img class='result-mascot loopy-float' src='{idle_uri}' alt='Loopy Pink'>"
                if idle_uri
                else ""
            )

            st.markdown(
                "<div class='result-card'>"
                "<div class='result-head'>"
                "<div>"
                "<div class='result-kicker'>Estimasi Biaya Bulanan (MonthlyCharges)</div>"
                "<div class='result-value-row'>"
                f"<span class='result-number'>{fmt_usd(result['display_value'])}</span>"
                "<span class='result-unit'>/ bulan</span>"
                "</div>"
                "</div>"
                f"{result_avatar}"
                "</div>"
                "<div class='result-caption'>Dihitung secara real-time dari model Linear Regression terlatih (satuan USD).</div>"
                f"<div class='pill-wrap'>{pills_html}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            if result["warning_msg"]:
                st.markdown(
                    f"<div class='notice-amber'><b>Catatan Validasi Domain:</b> {result['warning_msg']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                mae_val = float(metric_values.get("MAE", 0))
                low_est = max(0.0, result["display_value"] - mae_val)
                high_est = result["display_value"] + mae_val
                st.markdown(
                    f"<div class='notice-pink'><b>Rentang Referensi (±MAE {fmt_usd(mae_val)}):</b> "
                    f"sekitar <b>{fmt_usd(low_est)} – {fmt_usd(high_est)} / bulan</b>. "
                    "MAE adalah rata-rata selisih pada data uji, bukan batas pasti untuk satu pelanggan.</div>",
                    unsafe_allow_html=True,
                )

            if linear_params is not None:
                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown("**Kontribusi Faktor pada Profil Ini**")
                    contrib_df = build_contribution_df(linear_params, result["row"])
                    contrib_chart = (
                        alt.Chart(contrib_df)
                        .mark_bar(cornerRadiusEnd=6, size=20)
                        .encode(
                            x=alt.X("Kontribusi:Q", title="Pengaruh terhadap Biaya ($)"),
                            y=alt.Y("Faktor:N", sort="-x", title=None),
                            color=alt.condition(
                                alt.datum.Kontribusi >= 0,
                                alt.value("#ec4899"),
                                alt.value("#f9a8d4"),
                            ),
                            tooltip=[
                                alt.Tooltip("Faktor:N", title="Faktor"),
                                alt.Tooltip("Label:N", title="Kontribusi"),
                            ],
                        )
                        .properties(height=185)
                        .configure_view(strokeWidth=0)
                        .configure_axis(
                            labelFont="Inter",
                            labelFontSize=12,
                            titleFont="Inter",
                            titleFontSize=12,
                            labelColor="#62374f",
                            titleColor="#8a6076",
                            gridColor="#fce7f3",
                        )
                    )
                    st.altair_chart(contrib_chart, width="stretch")

    # Saved Scenario Comparison Table
    if st.session_state["history"]:
        render_section("Perbandingan Skenario Tersimpan")
        hist_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(
            hist_df.style.format({"Estimasi ($/bln)": "${:.2f}"}),
            hide_index=True,
            width="stretch",
        )
        if st.button("Hapus Riwayat Perbandingan", type="secondary"):
            st.session_state["history"] = []
            st.rerun()


# -----------------------------------------------------------------------------
# PAGE 3: ANALISIS MODEL
# -----------------------------------------------------------------------------
else:
    render_heading(
        "03 · Analisis Model",
        "Evaluasi & Interpretasi Model",
        "Tinjau akurasi pada data uji, perbandingan terhadap baseline, serta besar pengaruh masing-masing fitur.",
    )

    render_living_loopy_stage(
        mood="thinking",
        badge="Professor Loopy · Mode Analisis 🤓",
        message="Loopy sudah pakai kacamata khusus untuk membedah akurasi model! Klik atau elus Loopy, atau cek grafik aktual vs prediksi dan koefisien di bawah ya~ 🌸",
        height=248,
        stage_id="loopy_model",
    )

    render_metric_strip(metric_values)
    r2_val = float(metric_values.get("R2", 0)) * 100
    st.markdown(
        f"<div class='notice-pink'>Model menjelaskan sekitar <b>{r2_val:.2f}%</b> variasi biaya bulanan pada "
        f"<b>{test_rows:,}</b> data uji, dengan rata-rata selisih prediksi <b>{fmt_usd(metric_values.get('MAE', 0))}</b>.</div>",
        unsafe_allow_html=True,
    )

    render_section("Visualisasi Evaluasi & Koefisien")
    vis_left, vis_right = st.columns([1.15, 0.85], gap="large")

    with vis_left:
        with st.container(border=True):
            st.markdown("**Aktual vs Prediksi (Data Uji)**")
            st.caption("Garis putus-putus menunjukkan prediksi sempurna (y = x).")
            if predictions_df is not None and {
                "actual_MonthlyCharges",
                "predicted_MonthlyCharges",
            }.issubset(predictions_df.columns):
                plot_df = predictions_df[
                    ["actual_MonthlyCharges", "predicted_MonthlyCharges"]
                ].copy()
                if len(plot_df) > 600:
                    plot_df = plot_df.sample(600, random_state=42)
                min_v = float(min(plot_df["actual_MonthlyCharges"].min(), plot_df["predicted_MonthlyCharges"].min()))
                max_v = float(max(plot_df["actual_MonthlyCharges"].max(), plot_df["predicted_MonthlyCharges"].max()))
                diag_df = pd.DataFrame({"x": [min_v, max_v], "y": [min_v, max_v]})

                points = (
                    alt.Chart(plot_df)
                    .mark_circle(size=46, opacity=0.58, color="#ec4899")
                    .encode(
                        x=alt.X("actual_MonthlyCharges:Q", title="Biaya Aktual ($)"),
                        y=alt.Y("predicted_MonthlyCharges:Q", title="Biaya Prediksi ($)"),
                        tooltip=[
                            alt.Tooltip("actual_MonthlyCharges:Q", title="Aktual ($)", format="$.2f"),
                            alt.Tooltip("predicted_MonthlyCharges:Q", title="Prediksi ($)", format="$.2f"),
                        ],
                    )
                )
                diagonal = (
                    alt.Chart(diag_df)
                    .mark_line(strokeDash=[6, 4], color="#be185d", strokeWidth=1.8)
                    .encode(x="x:Q", y="y:Q")
                )
                scatter = (
                    (points + diagonal)
                    .properties(height=300)
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        labelFont="Inter",
                        labelFontSize=12,
                        titleFont="Inter",
                        titleFontSize=12,
                        labelColor="#62374f",
                        titleColor="#8a6076",
                        gridColor="#fce7f3",
                    )
                )
                st.altair_chart(scatter, width="stretch")
            else:
                st.info("File `test_predictions.csv` belum tersedia di folder `models/`.")

    with vis_right:
        with st.container(border=True):
            st.markdown("**Pengaruh Fitur (Koefisien Regresi)**")
            st.caption("Tambahan estimasi biaya ($) saat fitur bernilai Ya (+1 SD untuk tenure).")
            if linear_params is not None:
                coef_df = pd.DataFrame(
                    [
                        {"Fitur": FEATURE_LABELS[k], "Koefisien": v}
                        for k, v in linear_params["coefs"].items()
                    ]
                ).sort_values("Koefisien", ascending=False)

                coef_chart = (
                    alt.Chart(coef_df)
                    .mark_bar(cornerRadiusEnd=6, size=24, color="#ec4899")
                    .encode(
                        x=alt.X("Koefisien:Q", title="Pengaruh Biaya ($)"),
                        y=alt.Y("Fitur:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("Fitur:N", title="Fitur"),
                            alt.Tooltip("Koefisien:Q", title="Koefisien", format="+.2f"),
                        ],
                    )
                    .properties(height=300)
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        labelFont="Inter",
                        labelFontSize=12,
                        titleFont="Inter",
                        titleFontSize=12,
                        labelColor="#62374f",
                        titleColor="#8a6076",
                        gridColor="#fce7f3",
                    )
                )
                st.altair_chart(coef_chart, width="stretch")
            else:
                st.info("Koefisien regresi tidak tersedia untuk jenis pipeline ini.")

    if baseline_values:
        render_section("Perbandingan Model vs Baseline")
        compare = pd.DataFrame(
            [
                {
                    "Model": metadata.get("algorithm", "Linear Regression"),
                    "MAE ($)": metric_values.get("MAE"),
                    "RMSE ($)": metric_values.get("RMSE"),
                    "R²": metric_values.get("R2"),
                },
                {
                    "Model": "Baseline Rata-rata",
                    "MAE ($)": baseline_values.get("MAE"),
                    "RMSE ($)": baseline_values.get("RMSE"),
                    "R²": baseline_values.get("R2"),
                },
            ]
        )
        st.dataframe(
            compare.style.format({"MAE ($)": "${:.2f}", "RMSE ($)": "${:.2f}", "R²": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

    if predictions_df is not None and "absolute_error" in predictions_df.columns:
        with st.expander("Sampel Hasil Pengujian (10 Data Pertama)"):
            cols = [
                c
                for c in ["actual_MonthlyCharges", "predicted_MonthlyCharges", "absolute_error"]
                if c in predictions_df.columns
            ]
            sample = predictions_df[cols].head(10).rename(
                columns={
                    "actual_MonthlyCharges": "Aktual ($)",
                    "predicted_MonthlyCharges": "Prediksi ($)",
                    "absolute_error": "Error Absolut ($)",
                }
            )
            st.dataframe(
                sample.style.format("${:.2f}"),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Kamus Fitur & Encoding"):
        descriptions = pd.DataFrame(
            [
                ("tenure", "Lama berlangganan", "Numerik (0–72 bulan, distandardisasi)"),
                ("PhoneService", "Layanan telepon", "Biner (Tidak = 0 · Ya = 1)"),
                ("StreamingTV", "Layanan Streaming TV", "Biner (Tidak = 0 · Ya = 1, butuh Internet)"),
                ("InternetService", "Layanan internet", "Biner (Tidak = 0 · Ya = 1)"),
                ("PaperlessBilling", "Tagihan tanpa kertas", "Biner (Tidak = 0 · Ya = 1)"),
            ],
            columns=["Kolom Dataset", "Label Aplikasi", "Format & Aturan"],
        )
        st.dataframe(descriptions, width="stretch", hide_index=True)

    with st.expander("Konfigurasi Training & Versi Library"):
        d_left, d_right = st.columns(2)
        with d_left:
            st.markdown("**Konfigurasi Pipeline**")
            st.write(f"Algoritma: **{metadata.get('algorithm', 'Linear Regression')}**")
            st.write(f"Target: **{metadata.get('target', 'MonthlyCharges')}**")
            st.write(f"Dataset: **{metadata.get('dataset', 'Telco')}**")
            st.write(f"Data latih / uji: **{train_rows:,} / {test_rows:,}**")
            st.write(f"Random state: **{split_info.get('random_state', 42)}**")
        with d_right:
            st.markdown("**Versi Environment Training**")
            for library, version in versions.items():
                st.write(f"{library}: `{version}`")
        if version_mismatch:
            st.warning(
                f"Versi scikit-learn berbeda: training {trained_sklearn}, runtime {sklearn.__version__}."
            )

buddy_mood = live_mood if page == "Prediksi" else side_mood
buddy_badge = live_badge if page == "Prediksi" else side_badge
buddy_anim = live_anim if page == "Prediksi" else side_anim
buddy_uri = get_loopy_uri(buddy_mood)
if buddy_uri:
    st.markdown(
        "<div class='loopy-floating-buddy'>"
        f"<img class='{buddy_anim}' src='{buddy_uri}' alt='Loopy Buddy'>"
        "<div>"
        "<div class='loopy-floating-label'>Loopy Live 🌸</div>"
        f"<div class='loopy-floating-sub'>{buddy_badge.replace('Mood Loopy · ', '')}</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown("<div class='footer'>Telco Charge · Nauval</div>", unsafe_allow_html=True)
