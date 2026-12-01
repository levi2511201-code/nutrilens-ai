import csv
from datetime import date, datetime
import html
import io
import json
import os
import statistics
import tempfile
import threading
import time
import av
import cv2
from google import genai
from google.genai import types
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO

# --- CAU HINH HE THONG ---
STANDARD_GROUPS = ["tinh_bot", "protein", "chat_xo", "canh"]
GROUP_LABELS_VI = {
    "tinh_bot": "Tinh bột",
    "protein": "Chất đạm (Protein)",
    "chat_xo": "Chất xơ (Rau củ)",
    "canh": "Canh",
}
GROUP_ICONS = {
    "tinh_bot": "🍚",
    "protein": "🍗",
    "chat_xo": "🥬",
    "canh": "🥣",
}
ALLOWED_LABELS = [
    "tinh_bot", "protein", "chat_xo", "canh",
    "hon_hop_rau_thit", "khong_phai_do_an",
]

CONF_DEFAULT = 0.30
VISION_UPPER_CONF = 0.80
MAX_SESSION_API_CALLS = 5   # Gioi han API cho toan bo 1 luot quet/video
MIN_DETECT_AREA = 0.15      # Nguong toi thieu ghi nhan mon nho (%)
MIN_COMPARE_AREA = 0.30     # Nguong toi thieu de tinh ti le % doi chieu

DATA_FILE = "nutrilens_history.csv"
TRAY_DETAIL_FILE = "nutrilens_trays_detail.csv"
BASELINE_FILE = "nutrilens_baseline.json"
IMAGE_ROOT = "phan_tich_chi_tiet"
os.makedirs(IMAGE_ROOT, exist_ok=True)

DEFAULT_BASELINE = {
    "tinh_bot": 2.62,
    "protein": 6.99,
    "chat_xo": 1.83,
    "canh": 3.12,
}

# He so quy doi uoc luong khoi luong (gram cho moi 1% dien tich khung hinh)
DEFAULT_GRAM_FACTORS = {
    "tinh_bot": 91.50,
    "protein": 16.00,
    "chat_xo": 40.00,
    "canh": 37.00,
}

CSV_FIELDS = [
    "session_id", "ngay", "bua", "loai", "so_khay_loc_duoc", "thoi_gian",
    "tinh_bot", "protein", "chat_xo", "canh",
    "gemini_status", "co_mon_hon_hop", "folder_anh",
]

TRAY_FIELDS = [
    "session_id", "ngay", "bua", "loai", "khay_so",
    "tinh_bot", "protein", "chat_xo", "canh", "co_mon_hon_hop",
]

LABEL_MAP = {
    "rice": "tinh_bot", "tinh_bot": "tinh_bot", "tinh-bot": "tinh_bot",
    "com": "tinh_bot", "cơm": "tinh_bot",
    "meat": "protein", "protein": "protein", "thit": "protein",
    "thịt": "protein", "tom": "protein", "tôm": "protein",
    "vegetables": "chat_xo", "vegetable": "chat_xo", "chat_xo": "chat_xo",
    "chat-xo": "chat_xo", "chat_sơ": "chat_xo", "chat_so": "chat_xo", "rau": "chat_xo",
    "soup": "canh", "canh": "canh",
}

BOX_COLORS = {
    "tinh_bot": (255, 190, 0),
    "protein": (0, 80, 255),
    "chat_xo": (40, 200, 40),
    "canh": (255, 120, 40),
    "hon_hop_rau_thit": (180, 60, 220),
}

try:
    _api_key = None
    try:
        _api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass
    if not _api_key:
        _api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=_api_key) if _api_key else genai.Client()
except Exception:
    client = None

st.set_page_config(
    page_title="NutriLens AI — Giám sát Dinh dưỡng Bán trú & Nội trú",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- DESIGN SYSTEM: TRANG - XANH NUOC BIEN - XANH LA NGOC ---
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

:root {
    --ocean-dark: #0369A1;
    --ocean-main: #0284C7;
    --jade-dark: #0F766E;
    --jade-main: #0D9488;
    --surface: #FFFFFF;
    --border: #DCEBF4;
    --text-main: #0F172A;
    --text-muted: #475569;
    --shadow-sm: 0 2px 8px rgba(3, 105, 161, 0.05);
    --shadow-md: 0 8px 22px rgba(3, 105, 161, 0.08);
}

html, body, [class*="css"], .stApp {
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-main);
}

.stApp {
    background: linear-gradient(180deg, #EEF8FE 0%, #F5FBF9 45%, #FAFCFE 100%);
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px !important;
}

/* === SIDEBAR === */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
}
.sb-brand {
    background: linear-gradient(135deg, #0369A1 0%, #0D9488 100%);
    color: #FFFFFF;
    padding: 15px 18px;
    border-radius: 14px;
    margin-bottom: 14px;
}
.sb-brand-title {
    font-size: 1.12rem;
    font-weight: 800;
    margin: 0;
}
.sb-brand-sub {
    font-size: 0.78rem;
    color: #E0F2FE;
    margin: 3px 0 0 0;
}
.sb-section-title {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ocean-dark);
    margin: 12px 0 6px 0;
}

/* === HEADER & SYSTEM STATUS BAR === */
.nl-hero {
    background: linear-gradient(125deg, #0369A1 0%, #0284C7 50%, #0D9488 100%);
    border-radius: 16px;
    padding: 22px 28px;
    color: #FFFFFF;
    box-shadow: var(--shadow-md);
    margin-bottom: 14px;
}
.nl-hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.4px;
    margin: 0;
}
.nl-hero-sub {
    font-size: 0.93rem;
    color: #E0F2FE;
    margin: 6px 0 0 0;
}

.nl-sysbar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 18px;
    box-shadow: var(--shadow-sm);
}
.nl-sys-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.79rem;
    font-weight: 600;
    padding: 4px 11px;
    border-radius: 999px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    color: #334155;
}
.nl-sys-ok { background: #ECFDF5; border-color: #A7F3D0; color: #065F46; }
.nl-sys-warn { background: #FFFBEB; border-color: #FDE68A; color: #92400E; }
.nl-sys-err { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }

/* === TABS === */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: var(--surface);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
    margin-bottom: 16px;
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    height: 42px;
    border-radius: 10px;
    padding: 0 20px;
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--text-muted);
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #0284C7 0%, #0D9488 100%) !important;
    color: #FFFFFF !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* === KPI CARDS === */
.nl-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 12px 0 18px 0;
}
.nl-kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid #0284C7;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--shadow-sm);
}
.nl-kpi-card.tone-ok { border-top-color: #059669; }
.nl-kpi-card.tone-warn { border-top-color: #D97706; }
.nl-kpi-card.tone-danger { border-top-color: #DC2626; }
.nl-kpi-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}
.nl-kpi-label {
    font-size: 0.79rem;
    font-weight: 600;
    color: var(--text-muted);
}
.nl-kpi-val {
    font-size: 1.48rem;
    font-weight: 800;
    color: var(--text-main);
    line-height: 1.2;
}
.nl-kpi-sub {
    font-size: 0.76rem;
    color: var(--text-muted);
    margin-top: 5px;
}

/* === SECTION & CONTAINERS === */
.nl-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin: 6px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1.5px solid #E6F2FA;
}
.nl-section-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--ocean-dark);
    margin: 0;
}
.nl-section-caption {
    font-size: 0.8rem;
    color: var(--text-muted);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 15px !important;
    padding: 16px 18px !important;
    box-shadow: var(--shadow-sm) !important;
    margin-bottom: 14px !important;
}

/* === DATA TABLE === */
.nl-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
    margin: 8px 0 14px 0;
}
.nl-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    text-align: left;
}
.nl-table thead th {
    background: #F0F9FF;
    color: var(--ocean-dark);
    font-weight: 700;
    font-size: 0.77rem;
    text
