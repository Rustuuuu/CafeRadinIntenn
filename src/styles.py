"""Visual styling, color palette, brand logo embedding, and safe HTML UI components."""

from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

PALETTE = {
    "blue": "#2563EB",
    "sky": "#0EA5E9",
    "turquoise": "#14B8A6",
    "cyan": "#06B6D4",
    "purple": "#7C3AED",
    "violet": "#8B5CF6",
    "orange": "#F97316",
    "yellow": "#FACC15",
    "amber": "#D97706",
    "coral": "#FB7185",
    "pink": "#EC4899",
    "navy": "#0B2E4F",
    "white": "#FFFFFF",
    "bg": "#EAF8FB",
    "text": "#0B2E4F",
    "muted": "#64748B",
    "border": "#E2E8F0",
}

COLOR_SEQUENCE = [
    PALETTE["sky"],
    PALETTE["orange"],
    PALETTE["turquoise"],
    PALETTE["pink"],
    PALETTE["purple"],
    PALETTE["yellow"],
    PALETTE["blue"],
    PALETTE["coral"],
]

DEMAND_COLORS = {
    "Rendah": PALETTE["orange"],
    "Sedang": PALETTE["sky"],
    "Tinggi": PALETTE["turquoise"],
}

TIME_ORDER = ["Pagi", "Siang", "Sore", "Malam"]
DAY_TYPE_ORDER = ["Weekday", "Weekend"]
DAY_NAME_ORDER = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
DEMAND_ORDER = ["Rendah", "Sedang", "Tinggi"]


@lru_cache(maxsize=1)
def get_logo_data_uri() -> str:
    """Load the local brand logo PNG safely as a base64 data URI."""
    logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
    if not logo_path.exists() or not logo_path.is_file():
        return ""
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@lru_cache(maxsize=4)
def _asset_data_uri(filename: str, mime: str) -> str:
    """Load a local asset safely as a base64 data URI (empty string if missing)."""
    path = Path(__file__).resolve().parent.parent / "assets" / filename
    if not path.exists() or not path.is_file():
        return ""
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def get_background_data_uri() -> str:
    """Full-page sunset beach background (assets/bg_senja.jpg)."""
    return _asset_data_uri("bg_senja.jpg", "image/jpeg")


def get_hero_data_uri() -> str:
    """Hero banner beach image (assets/bg_pantai.png)."""
    return _asset_data_uri("bg_pantai.png", "image/png")


def get_logo_path() -> str:
    """Return resolved path to assets/logo.png if present."""
    logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
    return str(logo_path) if logo_path.exists() and logo_path.is_file() else ""


_THEME_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #0B2E4F;
    --ocean: #0EA5E9;
    --teal: #14B8A6;
    --sunset: #F97316;
    --pink: #EC4899;
    --violet: #7C3AED;
    --sun: #FACC15;
    --ink: #0B2E4F;
    --muted: #4B6477;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--ink);
}

/* ============ Full-page sunset beach background ============ */
.stApp {
    background:
        linear-gradient(180deg, rgba(11, 46, 79, 0.10) 0%, rgba(11, 46, 79, 0.28) 100%),
        url("__BG__") center center / cover no-repeat fixed;
    background-color: #5B3F9E;
}
header[data-testid="stHeader"] {
    background: transparent;
}
footer { visibility: hidden; }

/* Main content = frosted glass panel above the background */
.block-container {
    max-width: 1480px;
    margin: 1.1rem auto 2rem auto;
    padding: 1.5rem 2rem 2.2rem 2rem !important;
    background: rgba(255, 255, 255, 0.72);
    -webkit-backdrop-filter: blur(16px) saturate(1.35);
    backdrop-filter: blur(16px) saturate(1.35);
    border: 1px solid rgba(255, 255, 255, 0.75);
    border-radius: 30px;
    box-shadow: 0 24px 60px rgba(11, 30, 79, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    animation: fadeUp 0.55s ease both;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

h1, h2, h3, h4 { color: var(--navy); font-weight: 800; letter-spacing: -0.01em; }
h3 {
    background: linear-gradient(90deg, #0369A1, #7C3AED 55%, #EC4899);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
[data-testid="stCaptionContainer"] { color: var(--muted); }
hr { border-color: rgba(14, 165, 233, 0.25) !important; }

/* ============ Sidebar: deep ocean ============ */
section[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 20% 0%, rgba(250, 204, 21, 0.20) 0%, transparent 38%),
        radial-gradient(circle at 100% 100%, rgba(236, 72, 153, 0.28) 0%, transparent 45%),
        linear-gradient(185deg, #0B2E4F 0%, #0E5A8A 40%, #0F8B9D 78%, #14B8A6 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.25);
    box-shadow: 8px 0 30px rgba(11, 30, 79, 0.35);
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #F0FDFA;
    -webkit-text-fill-color: #F0FDFA;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, 0.28) !important; }

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.97) 0%, rgba(224, 247, 255, 0.95) 100%);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 18px;
    padding: 0.85rem 0.9rem;
    margin-bottom: 0.5rem;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.25);
}
.sidebar-brand-logo {
    width: 54px;
    height: 54px;
    border-radius: 50%;
    object-fit: cover;
    background: #FFFFFF;
    padding: 2px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.18);
    flex-shrink: 0;
}
section[data-testid="stSidebar"] .sidebar-brand-name,
.sidebar-brand-name {
    font-size: 0.98rem;
    font-weight: 800;
    color: #0B2E4F !important;
    -webkit-text-fill-color: #0B2E4F !important;
    line-height: 1.22;
    margin: 0;
}
section[data-testid="stSidebar"] .sidebar-brand-tag,
.sidebar-brand-tag {
    font-size: 0.74rem;
    font-weight: 700;
    color: #EA580C !important;
    -webkit-text-fill-color: #EA580C !important;
    margin: 0.15rem 0 0 0;
}

/* Navigation radio -> pill menu */
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.3rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 14px;
    padding: 0.5rem 0.8rem;
    margin: 0;
    width: 100%;
    transition: all 0.16s ease;
    cursor: pointer;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.22);
    transform: translateX(3px);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-weight: 600;
    font-size: 0.9rem;
    color: #F0FDFA;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, #F97316 0%, #EC4899 100%);
    border-color: rgba(255, 255, 255, 0.6);
    box-shadow: 0 8px 20px rgba(236, 72, 153, 0.45);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #FFFFFF;
    font-weight: 800;
}

/* Sidebar expander + info = light glass cards, dark text */
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid rgba(255, 255, 255, 0.8);
    border-radius: 16px;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] *,
section[data-testid="stSidebar"] [data-testid="stExpander"] p,
section[data-testid="stSidebar"] [data-testid="stExpander"] label {
    color: #0B2E4F;
    -webkit-text-fill-color: #0B2E4F;
}
section[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid rgba(255, 255, 255, 0.8);
    border-left: 5px solid #F97316;
    border-radius: 16px;
}
section[data-testid="stSidebar"] [data-testid="stAlert"] *,
section[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: #0B2E4F;
    -webkit-text-fill-color: #0B2E4F;
}

/* ============ Hero banner ============ */
.hero-banner {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(115deg, rgba(76, 29, 149, 0.80) 0%, rgba(219, 39, 119, 0.68) 34%, rgba(249, 115, 22, 0.55) 62%, rgba(14, 165, 233, 0.60) 100%),
        url("__HERO__") center 62% / cover no-repeat;
    border-radius: 24px;
    padding: 1.6rem 1.9rem 2.5rem 1.9rem;
    color: #FFFFFF;
    box-shadow: 0 18px 40px rgba(124, 58, 237, 0.35);
    margin-bottom: 1.35rem;
    display: flex;
    align-items: center;
    gap: 1.4rem;
    border: 1px solid rgba(255, 255, 255, 0.55);
}
.hero-banner::before {
    content: "";
    position: absolute;
    right: -60px;
    top: -70px;
    width: 260px;
    height: 260px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(254, 240, 138, 0.95) 0%, rgba(250, 204, 21, 0.55) 38%, transparent 70%);
    pointer-events: none;
}
.hero-banner::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: -1px;
    height: 34px;
    background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 60' preserveAspectRatio='none'><path d='M0,30 C150,60 300,0 450,28 C600,56 750,4 900,28 C1050,52 1125,20 1200,30 L1200,60 L0,60 Z' fill='rgba(255,255,255,0.35)'/><path d='M0,40 C200,10 350,60 600,38 C850,16 1000,56 1200,36 L1200,60 L0,60 Z' fill='rgba(255,255,255,0.55)'/></svg>") bottom / 100% 100% no-repeat;
    pointer-events: none;
}
.hero-logo-wrap {
    position: relative;
    z-index: 1;
    width: 88px;
    height: 88px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.97);
    padding: 4px;
    box-shadow: 0 0 0 4px rgba(255, 255, 255, 0.35), 0 10px 26px rgba(15, 23, 42, 0.35);
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
}
.hero-logo-wrap img {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    object-fit: cover;
}
.hero-content { position: relative; z-index: 1; flex: 1; min-width: 0; }
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.22);
    border: 1px solid rgba(255, 255, 255, 0.5);
    -webkit-backdrop-filter: blur(6px);
    backdrop-filter: blur(6px);
    color: #FEF08A;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 0.25rem 0.8rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}
.hero-title {
    font-size: 1.3rem;
    font-weight: 800;
    line-height: 1.35;
    margin: 0 0 0.45rem 0;
    color: #FFFFFF;
    text-shadow: 0 2px 10px rgba(30, 10, 80, 0.45);
}
.hero-subtitle {
    font-size: 0.88rem;
    color: rgba(255, 255, 255, 0.96);
    margin: 0;
    line-height: 1.5;
    text-shadow: 0 1px 6px rgba(30, 10, 80, 0.4);
}

/* ============ Section header ============ */
.section-header {
    --accent: #2563EB;
    background: linear-gradient(90deg, color-mix(in srgb, var(--accent) 20%, #FFFFFF) 0%, rgba(255, 255, 255, 0.92) 62%);
    border-left: 6px solid var(--accent);
    border-radius: 16px;
    padding: 0.95rem 1.3rem;
    margin: 0.3rem 0 1rem 0;
    box-shadow: 0 8px 20px color-mix(in srgb, var(--accent) 18%, transparent);
    border-top: 1px solid color-mix(in srgb, var(--accent) 25%, #FFFFFF);
    border-right: 1px solid color-mix(in srgb, var(--accent) 25%, #FFFFFF);
    border-bottom: 1px solid color-mix(in srgb, var(--accent) 25%, #FFFFFF);
}
.section-header h2 {
    margin: 0;
    font-size: 1.2rem;
    font-weight: 800;
    color: var(--navy);
}
.section-header p {
    margin: 0.25rem 0 0 0;
    font-size: 0.86rem;
    color: var(--muted);
}

/* ============ KPI cards ============ */
.kpi-card {
    --accent: #2563EB;
    position: relative;
    overflow: hidden;
    background: linear-gradient(150deg, color-mix(in srgb, var(--accent) 16%, #FFFFFF) 0%, #FFFFFF 70%);
    border-radius: 18px;
    padding: 1rem 1.1rem;
    border: 1px solid color-mix(in srgb, var(--accent) 28%, #FFFFFF);
    box-shadow: 0 10px 24px color-mix(in srgb, var(--accent) 20%, transparent);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    height: 100%;
    margin-bottom: 0.5rem;
}
.kpi-card::after {
    content: "";
    position: absolute;
    right: -28px;
    bottom: -34px;
    width: 104px;
    height: 104px;
    border-radius: 50%;
    background: color-mix(in srgb, var(--accent) 22%, transparent);
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 32px color-mix(in srgb, var(--accent) 34%, transparent);
}
.kpi-top {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    margin-bottom: 0.45rem;
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: color-mix(in srgb, var(--accent) 55%, #0B2E4F);
    line-height: 1.25;
}
.kpi-pill {
    font-size: 0.68rem;
    font-weight: 800;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    color: #FFFFFF;
    white-space: nowrap;
    flex-shrink: 0;
    box-shadow: 0 3px 8px rgba(0, 0, 0, 0.18);
}
.kpi-value {
    position: relative;
    z-index: 1;
    font-size: 1.52rem;
    font-weight: 800;
    color: var(--navy);
    line-height: 1.2;
    margin-bottom: 0.28rem;
    word-break: break-word;
}
.kpi-delta {
    position: relative;
    z-index: 1;
    font-size: 0.77rem;
    color: #3F566A;
    font-weight: 600;
    line-height: 1.35;
}

/* ============ Insight box ============ */
.insight-box {
    --accent: #14B8A6;
    background: linear-gradient(100deg, color-mix(in srgb, var(--accent) 15%, #FFFFFF) 0%, rgba(255, 255, 255, 0.95) 70%);
    border: 1px solid color-mix(in srgb, var(--accent) 25%, #FFFFFF);
    border-radius: 16px;
    padding: 1rem 1.15rem;
    box-shadow: 0 8px 20px color-mix(in srgb, var(--accent) 15%, transparent);
    margin-bottom: 0.9rem;
}
.insight-title {
    font-size: 0.94rem;
    font-weight: 800;
    color: var(--navy);
    margin-bottom: 0.35rem;
}
.insight-body {
    font-size: 0.86rem;
    color: #3F566A;
    line-height: 1.55;
}

/* ============ Charts / tables as colourful cards ============ */
div[data-testid="stPlotlyChart"] {
    background:
        linear-gradient(#FFFFFF, #FFFFFF) padding-box,
        linear-gradient(120deg, #0EA5E9, #14B8A6 35%, #FACC15 62%, #F97316 82%, #EC4899) border-box;
    border: 2px solid transparent;
    border-radius: 18px;
    padding: 0.85rem 0.85rem 0.45rem 0.85rem;
    box-shadow: 0 10px 26px rgba(14, 116, 144, 0.16);
    overflow: visible !important;
}
div[data-testid="stDataFrame"] {
    border: 2px solid rgba(14, 165, 233, 0.35);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 8px 22px rgba(14, 116, 144, 0.14);
    background: #FFFFFF;
}
div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid rgba(14, 165, 233, 0.30);
    border-radius: 16px;
}
div[data-testid="stAlert"] { border-radius: 16px; }
div[data-testid="stMetric"] {
    background: linear-gradient(150deg, #E0F7FF, #FFFFFF);
    border: 1px solid rgba(14, 165, 233, 0.3);
    border-radius: 16px;
    padding: 0.8rem 1rem;
    box-shadow: 0 8px 20px rgba(14, 165, 233, 0.14);
}

/* ============ Tabs ============ */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: linear-gradient(90deg, rgba(224, 247, 255, 0.95), rgba(255, 237, 213, 0.95));
    padding: 0.4rem;
    border-radius: 16px;
    border: 1px solid rgba(14, 165, 233, 0.28);
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    font-weight: 700;
    padding: 0.5rem 1rem;
    color: #0B2E4F;
    transition: background 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover { background: rgba(255, 255, 255, 0.85); }
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #F97316, #EC4899);
    color: #FFFFFF !important;
    box-shadow: 0 6px 14px rgba(236, 72, 153, 0.38);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* ============ Buttons & inputs ============ */
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #0EA5E9, #14B8A6);
    color: #FFFFFF;
    font-weight: 800;
    border: none;
    border-radius: 999px;
    padding: 0.5rem 1.3rem;
    box-shadow: 0 8px 18px rgba(14, 165, 233, 0.38);
    transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    filter: brightness(1.07);
    color: #FFFFFF;
    box-shadow: 0 12px 24px rgba(20, 184, 166, 0.45);
}
.stDownloadButton > button { background: linear-gradient(90deg, #F97316, #EC4899); box-shadow: 0 8px 18px rgba(236, 72, 153, 0.38); }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    border-radius: 12px;
    border-color: rgba(14, 165, 233, 0.4);
    background: rgba(255, 255, 255, 0.96);
}
span[data-baseweb="tag"] {
    background: linear-gradient(90deg, #0EA5E9, #14B8A6) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
}
span[data-baseweb="tag"] * { color: #FFFFFF !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #0EA5E9, #EC4899); border-radius: 999px; }
::-webkit-scrollbar-track { background: rgba(255, 255, 255, 0.35); }

@media (max-width: 768px) {
    .block-container { margin: 0.4rem; padding: 1rem !important; border-radius: 20px; }
    .hero-banner { flex-direction: column; align-items: flex-start; padding: 1.15rem 1.15rem 2.2rem 1.15rem; }
    .hero-logo-wrap { width: 66px; height: 66px; }
    .hero-title { font-size: 1.06rem; }
    .kpi-value { font-size: 1.3rem; }
}

/* ============ Perapian kartu KPI ============ */
.kpi-card { container-type: inline-size; min-height: 178px; }
.kpi-top { flex-direction: column; align-items: flex-start; min-height: 4rem; }
.kpi-value { font-size: clamp(1.05rem, 13cqi, 1.52rem); }

/* ============ Logo kampus ============ */
.sidebar-brand-logo.campus { object-fit: contain; }
.hero-logo-wrap.campus img { object-fit: contain; border-radius: 0; padding: 3px; }
.hero-logo-wrap.cafe { margin-left: auto; }

/* Efek kaca dipindah ke lapisan belakang agar tombol chatbot tetap menempel di layar */
.block-container { position: relative; -webkit-backdrop-filter: none; backdrop-filter: none; animation: none; }
.block-container::before {
    content: ""; position: absolute; inset: 0; z-index: -1; border-radius: inherit;
    -webkit-backdrop-filter: blur(16px) saturate(1.35); backdrop-filter: blur(16px) saturate(1.35);
}

/* ============ Chatbot melayang di kanan bawah ============ */
.st-key-chatbot { position: fixed; right: 1.5rem; bottom: 4rem; z-index: 999990; width: auto !important; }
.st-key-chatbot [data-testid="stPopover"] button {
    background: linear-gradient(90deg, #F97316, #EC4899);
    border: 2px solid #FFFFFF;
    border-radius: 999px;
    padding: 0.8rem 1.4rem;
    box-shadow: 0 10px 26px rgba(236, 72, 153, 0.5);
}
.st-key-chatbot [data-testid="stPopover"] button p { color: #FFFFFF; font-weight: 800; font-size: 1rem; }
div[data-testid="stPopoverBody"] { width: min(420px, calc(100vw - 2rem)); }
.block-container { padding-bottom: 7rem !important; }

@media (max-width: 768px) {
    .hero-logo-wrap.cafe { display: none; }
    .st-key-chatbot { right: 0.8rem; }
}
"""


def inject_custom_css() -> None:
    """Inject the full-colour tropical sunset-beach theme with image background."""
    css = _THEME_CSS.replace("__BG__", get_background_data_uri()).replace("__HERO__", get_hero_data_uri())
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render sidebar branding card with logo safely."""
    logo_uri = get_logo_data_uri()
    logo_html = (
        f'<img class="sidebar-brand-logo" src="{logo_uri}" alt="Logo Cafe Pantai Raden Intan" />'
        if logo_uri
        else ""
    )
    campus_uri = _asset_data_uri("logo_teknokrat.png", "image/png")
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <img class="sidebar-brand-logo campus" src="{campus_uri}" alt="Logo Universitas Teknokrat Indonesia" />
            <div>
                <p class="sidebar-brand-name">Universitas Teknokrat Indonesia</p>
                <p class="sidebar-brand-tag">Proyek Visualisasi Data</p>
            </div>
        </div>
        <div class="sidebar-brand">
            {logo_html}
            <div>
                <p class="sidebar-brand-name">Cafe Pantai Raden Intan</p>
                <p class="sidebar-brand-tag">BI &amp; Demand Analytics</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(title: str, subtitle: str, badge: str = "Business Intelligence & Machine Learning") -> None:
    """Render top hero banner with circular logo and XSS-safe HTML escaping."""
    safe_badge = html.escape(badge)
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    logo_uri = get_logo_data_uri()
    campus_uri = _asset_data_uri("logo_teknokrat.png", "image/png")
    campus_block = f'<div class="hero-logo-wrap campus"><img src="{campus_uri}" alt="Logo Universitas Teknokrat Indonesia" /></div>'
    logo_block = (
        f'<div class="hero-logo-wrap cafe"><img src="{logo_uri}" alt="Logo Cafe Pantai Raden Intan" /></div>'
        if logo_uri
        else ""
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            {campus_block}
            <div class="hero-content">
                <div class="hero-badge">{safe_badge}</div>
                <div class="hero-title">{safe_title}</div>
                <div class="hero-subtitle">{safe_sub}</div>
            </div>
            {logo_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: str, accent_color: str = PALETTE["blue"]) -> None:
    """Render styled page section header safely."""
    safe_title = html.escape(title)
    safe_desc = html.escape(description)
    safe_color = accent_color if accent_color.startswith("#") else PALETTE["blue"]
    st.markdown(
        f"""
        <div class="section-header" style="--accent: {safe_color};">
            <h2>{safe_title}</h2>
            <p>{safe_desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str,
    pill_text: str = "Live",
    accent: str = PALETTE["blue"],
) -> None:
    """Render a single KPI card with safe escaped text."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_delta = html.escape(delta)
    safe_pill = html.escape(pill_text)
    safe_accent = accent if accent.startswith("#") else PALETTE["blue"]
    pill_text_color = "#0F172A" if safe_accent.upper() == "#FACC15" else "#FFFFFF"
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {safe_accent};">
            <div class="kpi-top">
                <span class="kpi-label">{safe_label}</span>
                <span class="kpi-pill" style="background: {safe_accent}; color: {pill_text_color};">{safe_pill}</span>
            </div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-delta">{safe_delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_box(title: str, body: str, border_color: str = PALETTE["turquoise"]) -> None:
    """Render an analytical insight card safely."""
    safe_title = html.escape(title)
    safe_body = html.escape(body)
    safe_color = border_color if border_color.startswith("#") else PALETTE["turquoise"]
    st.markdown(
        f"""
        <div class="insight-box" style="--accent: {safe_color}; border-left: 5px solid {safe_color};">
            <div class="insight-title">{safe_title}</div>
            <div class="insight-body">{safe_body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(
    fig,
    height: int = 420,
    bottom_margin: int = 76,
    right_margin: int = 24,
    legend_y: float = -0.22,
):
    """Apply colourful tropical styling with zero title-vs-legend overlap."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        colorway=COLOR_SEQUENCE,
        margin=dict(l=28, r=right_margin, t=64, b=bottom_margin),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F4FCFE",
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#0B2E4F", size=12),
        title=dict(
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
            pad=dict(t=4, b=10),
            font=dict(size=14, color="#0B2E4F"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#BAE6FD",
            borderwidth=0,
            font=dict(size=11),
            title_text="",
        ),
        hoverlabel=dict(bgcolor="#0B2E4F", font_color="#FFFFFF", font_size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#DDF1F7", zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#DDF1F7", zeroline=False, automargin=True)
    return fig
