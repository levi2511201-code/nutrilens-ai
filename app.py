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
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}
.nl-table tbody td {
    padding: 11px 14px;
    border-bottom: 1px solid #F1F5F9;
    color: var(--text-main);
}
.nl-table tbody tr:last-child td {
    border-bottom: none;
}
.nl-table tbody tr:hover {
    background-color: #F8FCFF;
}
.nl-badge {
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
}
.nl-badge-ok { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.nl-badge-warn { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.nl-badge-danger { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.nl-badge-neutral { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; }
.nl-badge-blue { background: #E0F2FE; color: #0369A1; border: 1px solid #BAE6FD; }

/* === BUTTONS === */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0284C7 0%, #0D9488 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.25rem !important;
}
.stButton > button[kind="secondary"],
.stDownloadButton > button {
    border: 1.5px solid #7DD3FC !important;
    color: var(--ocean-dark) !important;
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* === FOOTER === */
.nl-footer {
    margin-top: 32px;
    padding: 16px 20px;
    border-top: 1px solid var(--border);
    background: #FFFFFF;
    border-radius: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.8rem;
    color: var(--text-muted);
}

@media (max-width: 1024px) {
    .nl-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
    .nl-kpi-grid { grid-template-columns: 1fr; }
}
</style>
""",
    unsafe_allow_html=True,
)

# Khoi tao session state
if "cam_areas" not in st.session_state:
    st.session_state.cam_areas = []
if "cam_imgs" not in st.session_state:
    st.session_state.cam_imgs = []
if "cam_mixed_flags" not in st.session_state:
    st.session_state.cam_mixed_flags = []
if "cam_key" not in st.session_state:
    st.session_state.cam_key = 0
if "cam_api_tracker" not in st.session_state:
    st.session_state.cam_api_tracker = {
        "calls": 0, "success": 0, "errors": 0, "last_error": "", "mixed_count": 0
    }


# ==================== UI COMPONENTS ====================
def render_kpi_grid(cards):
    items = []
    for c in cards:
        tone = c.get("tone", "default")
        title = html.escape(str(c.get("label", "")))
        val = html.escape(str(c.get("value", "")))
        sub = html.escape(str(c.get("sub", "")))
        icon = c.get("icon", "📊")
        items.append(
            f'<div class="nl-kpi-card tone-{tone}">'
            f'<div class="nl-kpi-head">'
            f'<span class="nl-kpi-label">{title}</span>'
            f'<span>{icon}</span>'
            f'</div>'
            f'<div class="nl-kpi-val">{val}</div>'
            f'<div class="nl-kpi-sub">{sub}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="nl-kpi-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def render_section_header(title, caption=""):
    cap_html = f'<span class="nl-section-caption">{html.escape(caption)}</span>' if caption else ""
    st.markdown(
        f'<div class="nl-section-head">'
        f'<h3 class="nl-section-title">{html.escape(title)}</h3>'
        f'{cap_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_badge(text, variant="neutral"):
    return f'<span class="nl-badge nl-badge-{variant}">{html.escape(str(text))}</span>'


def render_html_table(headers, rows):
    th_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    tr_list = [
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    ]
    st.markdown(
        '<div class="nl-table-wrap"><table class="nl-table">'
        f'<thead><tr>{th_html}</tr></thead>'
        f'<tbody>{"".join(tr_list)}</tbody>'
        '</table></div>',
        unsafe_allow_html=True,
    )


# ==================== EXCEL EXPORT (TOI GIAN & CHUYEN NGHIEP) ====================
def build_styled_excel_bytes(df, sheet_name="Du_lieu"):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]

    header_fill = PatternFill(start_color="0D9488", end_color="0D9488", fill_type="solid")
    zebra_fill = PatternFill(start_color="F4FBF9", end_color="F4FBF9", fill_type="solid")
    white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=11, bold=False, color="0F172A")

    thin_side = Side(border_style="thin", color="D1E5E0")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    headers = list(df.columns)
    ws.append(headers)
    ws.row_dimensions[1].height = 26

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = cell_border

    for r_idx, row_vals in enumerate(df.itertuples(index=False), start=2):
        ws.append(list(row_vals))
        ws.row_dimensions[r_idx].height = 21
        row_fill = zebra_fill if r_idx % 2 == 1 else white_fill
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.fill = row_fill
            cell.font = data_font
            cell.border = cell_border
            if isinstance(val, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    for col_idx, col_name in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        max_len = len(str(col_name))
        for r_idx in range(2, len(df) + 2):
            val_str = str(ws.cell(row=r_idx, column=col_idx).value or "")
            if len(val_str) > max_len:
                max_len = len(val_str)
        ws.column_dimensions[col_letter].width = min(max_len + 5, 42)

    ws.freeze_panes = "A2"
    if len(headers) > 0:
        last_col = get_column_letter(len(headers))
        last_row = max(1, len(df) + 1)
        ws.auto_filter.ref = f"A1:{last_col}{last_row}"

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ==================== DATA & CALIBRATION ====================
def safe_float(val, default=0.0):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def normalize_label(raw_name):
    key = str(raw_name).strip().lower()
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    if "tinh" in key or "rice" in key or "cơm" in key:
        return "tinh_bot"
    if "prot" in key or "meat" in key or "thịt" in key or "tôm" in key:
        return "protein"
    if "veg" in key or "xo" in key or "sơ" in key or "rau" in key:
        return "chat_xo"
    if "soup" in key or "canh" in key:
        return "canh"
    return key


def load_calibration():
    base = DEFAULT_BASELINE.copy()
    grams = DEFAULT_GRAM_FACTORS.copy()
    is_custom = sum(base.values()) > 0
    if os.path.exists(BASELINE_FILE):
        try:
            with open(BASELINE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for g in STANDARD_GROUPS:
                base[g] = max(0.0, safe_float(raw.get(g, DEFAULT_BASELINE[g])))
            if isinstance(raw.get("gram_factors"), dict):
                for g in STANDARD_GROUPS:
                    grams[g] = max(0.1, safe_float(raw["gram_factors"].get(g, DEFAULT_GRAM_FACTORS[g])))
            is_custom = sum(base.values()) > 0
        except Exception:
            pass
    return base, grams, is_custom


def save_calibration(base_data, gram_factors=None):
    _, existing_grams, _ = load_calibration()
    g_factors = gram_factors if gram_factors is not None else existing_grams
    payload = {
        g: round(max(0.0, safe_float(base_data.get(g, 0.0))), 2)
        for g in STANDARD_GROUPS
    }
    payload["gram_factors"] = {
        g: round(max(0.1, safe_float(g_factors.get(g, DEFAULT_GRAM_FACTORS[g]))), 2)
        for g in STANDARD_GROUPS
    }
    with open(BASELINE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_history():
    if not os.path.exists(DATA_FILE):
        return []
    with open(DATA_FILE, mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_tray_details():
    if not os.path.exists(TRAY_DETAIL_FILE):
        return []
    with open(TRAY_DETAIL_FILE, mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_session_data(ngay_str, bua_str, loai_str, area_list, annotated_imgs):
    if not ngay_str or not bua_str or not loai_str:
        return False, "Thiếu thông tin ngày, bữa ăn hoặc thời điểm quét."
    if not area_list or len(area_list) == 0:
        return False, "Không có khay hợp lệ nào được nhận diện."
    if len(area_list) != len(annotated_imgs):
        return False, "Số lượng ảnh trích xuất không khớp với số khay phân tích."
    for idx, item in enumerate(area_list, start=1):
        for g in STANDARD_GROUPS:
            val = safe_float(item.get(g, -1.0), -1.0)
            if val < 0.0 or val > 100.0:
                return False, f"Giá trị diện tích không hợp lệ ở khay #{idx} nhóm {g}: {val}%."
    return True, "Hợp lệ"


def save_session(ngay_str, bua_str, loai_str, area_list, annotated_imgs, mixed_flags, api_tracker, use_vision_api):
    ok, msg = validate_session_data(ngay_str, bua_str, loai_str, area_list, annotated_imgs)
    if not ok:
        raise ValueError(msg)

    now = datetime.now()
    ts = now.strftime("%H:%M:%S")
    unique_stamp = now.strftime("%H%M%S_%f")[:10]
    safe_bua = bua_str.replace(" ", "_")
    safe_loai = "Truoc_an" if "trước" in loai_str.lower() else "Sau_an"
    session_id = f"{ngay_str.replace('/', '-')}_{safe_bua}_{safe_loai}_{unique_stamp}"
    folder_path = os.path.join(IMAGE_ROOT, session_id)
    os.makedirs(folder_path, exist_ok=True)

    for i, img_rgb in enumerate(annotated_imgs, start=1):
        out_path = os.path.join(folder_path, f"khay_{i:02d}.jpg")
        Image.fromarray(img_rgb).save(out_path, quality=88)

    tray_file_exists = os.path.exists(TRAY_DETAIL_FILE) and os.path.getsize(TRAY_DETAIL_FILE) > 0
    with open(TRAY_DETAIL_FILE, mode="a", encoding="utf-8-sig", newline="") as f_t:
        t_writer = csv.DictWriter(f_t, fieldnames=TRAY_FIELDS)
        if not tray_file_exists:
            t_writer.writeheader()
        for i, d in enumerate(area_list, start=1):
            has_mix = "Có" if (i - 1 < len(mixed_flags) and mixed_flags[i - 1]) else "Không"
            t_writer.writerow({
                "session_id": session_id,
                "ngay": ngay_str,
                "bua": bua_str,
                "loai": loai_str,
                "khay_so": i,
                "tinh_bot": round(d.get("tinh_bot", 0.0), 2),
                "protein": round(d.get("protein", 0.0), 2),
                "chat_xo": round(d.get("chat_xo", 0.0), 2),
                "canh": round(d.get("canh", 0.0), 2),
                "co_mon_hon_hop": has_mix,
            })

    if not use_vision_api:
        gem_status = "Tắt"
    elif api_tracker["errors"] > 0:
        gem_status = f"Lỗi ({api_tracker['errors']}/{api_tracker['calls']})"
    elif api_tracker["calls"] > 0:
        gem_status = f"OK ({api_tracker['success']}/{api_tracker['calls']})"
    else:
        gem_status = "Không cần gọi (YOLO tự tin >= 0.80)"

    n = len(area_list)
    record = {
        "session_id": session_id,
        "ngay": ngay_str,
        "bua": bua_str,
        "loai": loai_str,
        "so_khay_loc_duoc": n,
        "thoi_gian": ts,
        "gemini_status": gem_status,
        "co_mon_hon_hop": "Có" if any(mixed_flags) else "Không",
        "folder_anh": session_id,
    }
    for g in STANDARD_GROUPS:
        record[g] = round(sum(d.get(g, 0.0) for d in area_list) / n, 2)

    file_exists = os.path.exists(DATA_FILE) and os.path.getsize(DATA_FILE) > 0
    with open(DATA_FILE, mode="a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    return record


# ==================== COMPUTER VISION & GEMINI AI ====================
def compute_roi_sharpness(frame_bgr, boxes=None):
    h, w = frame_bgr.shape[:2]
    if boxes:
        x1 = max(0, min(b[0] for b in boxes) - 10)
        y1 = max(0, min(b[1] for b in boxes) - 10)
        x2 = min(w, max(b[2] for b in boxes) + 10)
        y2 = min(h, max(b[3] for b in boxes) + 10)
        roi = frame_bgr[y1:y2, x1:x2]
    else:
        roi = frame_bgr[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)]
    if roi.size == 0:
        roi = frame_bgr
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_roi_histogram(frame_bgr, boxes=None):
    h, w = frame_bgr.shape[:2]
    if boxes:
        x1 = max(0, min(b[0] for b in boxes))
        y1 = max(0, min(b[1] for b in boxes))
        x2 = min(w, max(b[2] for b in boxes))
        y2 = min(h, max(b[3] for b in boxes))
        roi = frame_bgr[y1:y2, x1:x2]
    else:
        roi = frame_bgr
    if roi.size == 0:
        roi = frame_bgr
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def crop_with_padding(pil_img, box_xyxy, pad_ratio=0.12):
    w, h = pil_img.size
    x1, y1, x2, y2 = box_xyxy
    bw = max(1.0, float(x2) - float(x1))
    bh = max(1.0, float(y2) - float(y1))
    nx1 = max(0, int(float(x1) - bw * pad_ratio))
    ny1 = max(0, int(float(y1) - bh * pad_ratio))
    nx2 = min(w, int(float(x2) + bw * pad_ratio))
    ny2 = min(h, int(float(y2) + bh * pad_ratio))
    return pil_img.crop((nx1, ny1, nx2, ny2))


@st.cache_data(ttl=3600)
def get_flash_model_candidates():
    fallback = ["gemini-2.5-flash", "gemini-2.0-flash"]
    if client is None:
        return []
    try:
        candidates = []
        blocked = ("embedding", "imagen", "veo", "tts", "live", "audio", "robotics", "computer-use")
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            low = raw_name.lower()
            if "gemini" in low and "flash" in low and not any(b in low for b in blocked):
                actions = getattr(m, "supported_actions", None) or []
                if not actions or "generateContent" in actions:
                    candidates.append(raw_name.replace("models/", ""))
        unique_sorted = sorted(set(candidates), reverse=True)
        return unique_sorted if unique_sorted else fallback
    except Exception:
        return fallback


def verify_food_crop(crop_img, yolo_label, api_tracker):
    if client is None or api_tracker["calls"] >= MAX_SESSION_API_CALLS:
        return yolo_label

    models_to_try = get_flash_model_candidates()
    if not models_to_try:
        api_tracker["calls"] += 1
        api_tracker["errors"] += 1
        api_tracker["last_error"] = "Không tìm thấy model Gemini Flash khả dụng cho API Key."
        return yolo_label

    buf = io.BytesIO()
    crop_img.save(buf, format="JPEG", quality=85)
    img_bytes = buf.getvalue()
    prompt = (
        f"YOLO du doan vung anh nay la '{yolo_label}'. "
        "Chi tra ve DUY NHAT MOT trong cac nhan sau: "
        "tinh_bot, protein, chat_xo, canh, hon_hop_rau_thit, khong_phai_do_an. "
        "Quy tac: Neu la mon xao co ca rau cu lan thit ro ret (nhu cu cai/ca rot xao thit bam) thi tra ve hon_hop_rau_thit. "
        "Neu la ban tay, thia, dua, khay inox trong thi tra ve khong_phai_do_an."
    )
    api_tracker["calls"] += 1
    last_err = ""
    for model_name in models_to_try[:3]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
            )
            reply = (resp.text or "").strip().lower()
            for lbl in ALLOWED_LABELS:
                if reply == lbl or reply.startswith(lbl):
                    api_tracker["success"] += 1
                    return lbl
            last_err = f"Phản hồi không hợp lệ ({model_name}): {reply[:40]}"
        except Exception as exc:
            last_err = f"[{model_name}] {str(exc)[:80]}"
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            break

    api_tracker["errors"] += 1
    api_tracker["last_error"] = last_err
    return yolo_label


@st.cache_resource
def load_model_safe(model_path="best.pt"):
    if not os.path.exists(model_path):
        return None, f"Không tìm thấy tệp mô hình `{model_path}` trong thư mục dự án."
    try:
        m = YOLO(model_path)
        return m, None
    except Exception as exc:
        return None, f"Lỗi khởi tạo mô hình `{model_path}`: {exc}"


def analyze_frame(frame_bgr, model, conf_val, use_vision_api=False, reject_edge_tray=False, api_tracker=None):
    """Phan tich 1 khung hinh voi ban do pixel doc quyen (chong tinh trung dien tich)."""
    if api_tracker is None:
        api_tracker = {"calls": 0, "success": 0, "errors": 0, "last_error": "", "mixed_count": 0}

    r = model.predict(
        source=frame_bgr,
        imgsz=432,
        conf=conf_val,
        agnostic_nms=True,
        verbose=False,
    )[0]
    annotated_bgr = frame_bgr.copy()
    h_img, w_img = r.orig_shape
    total_pixels = float(max(1, h_img * w_img))

    if r.boxes is None or len(r.boxes.cls) == 0:
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), {}, False, [], False

    pil_full = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    classes = [int(c) for c in r.boxes.cls]
    confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else [1.0] * len(classes)
    boxes_np = r.boxes.xyxy.cpu().numpy()
    has_masks = r.masks is not None and r.masks.data is not None
    masks_np = r.masks.data.cpu().numpy() if has_masks else None

    owner_map = np.full((h_img, w_img), -1, dtype=np.int32)
    conf_map = np.zeros((h_img, w_img), dtype=np.float32)

    valid_items = []
    has_mixed_dish = False

    for idx, cls_id in enumerate(classes):
        lbl = normalize_label(model.names[cls_id])
        conf_item = float(confs[idx])

        if (
            use_vision_api
            and api_tracker["calls"] < MAX_SESSION_API_CALLS
            and (conf_val <= conf_item < VISION_UPPER_CONF)
        ):
            crop_img = crop_with_padding(pil_full, boxes_np[idx])
            verified = verify_food_crop(crop_img, lbl, api_tracker)
            if verified == "khong_phai_do_an":
                continue
            lbl = verified

        if lbl not in STANDARD_GROUPS and lbl != "hon_hop_rau_thit":
            continue

        x1, y1, x2, y2 = [int(v) for v in boxes_np[idx]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if has_masks:
            m = cv2.resize(masks_np[idx], (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0.5
        else:
            m = np.zeros((h_img, w_img), dtype=bool)
            m[y1:y2, x1:x2] = True

        item_idx = len(valid_items)
        update_mask = m & (conf_item > conf_map)
        owner_map[update_mask] = item_idx
        conf_map[update_mask] = conf_item

        valid_items.append({
            "lbl": lbl,
            "conf": conf_item,
            "box": (x1, y1, x2, y2),
        })

    if not valid_items:
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), {}, False, [], False

    norm_areas = {g: 0.0 for g in STANDARD_GROUPS}
    valid_boxes = []

    for item_idx, item in enumerate(valid_items):
        area_px = float((owner_map == item_idx).sum())
        area_pct = (area_px / total_pixels) * 100.0
        if area_pct < MIN_DETECT_AREA:
            continue

        lbl = item["lbl"]
        x1, y1, x2, y2 = item["box"]
        valid_boxes.append((x1, y1, x2, y2))

        if lbl == "hon_hop_rau_thit":
            norm_areas["chat_xo"] += area_pct * 0.5
            norm_areas["protein"] += area_pct * 0.5
            has_mixed_dish = True
            api_tracker["mixed_count"] += 1
        else:
            norm_areas[lbl] += area_pct

        color = BOX_COLORS.get(lbl, (0, 255, 255))
        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated_bgr,
            f"{lbl} {item['conf']:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
        )

    if not valid_boxes:
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), {}, False, [], False

    is_edge_touched = False
    if reject_edge_tray:
        margin_x = int(w_img * 0.015)
        margin_y = int(h_img * 0.015)
        ux1 = min(b[0] for b in valid_boxes)
        uy1 = min(b[1] for b in valid_boxes)
        ux2 = max(b[2] for b in valid_boxes)
        uy2 = max(b[3] for b in valid_boxes)
        if ux1 <= margin_x or uy1 <= margin_y or ux2 >= (w_img - margin_x) or uy2 >= (h_img - margin_y):
            is_edge_touched = True

    return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), norm_areas, is_edge_touched, valid_boxes, has_mixed_dish


# ==================== WEBRTC VIDEO PROCESSOR (TU DONG QUET TREN WEB) ====================
class NutriLensWebRTCProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.conf_val = CONF_DEFAULT
        self.blur_thresh = 30.0
        self.reject_edge = True
        self.use_vision_api = False

        self.state = "READY"
        self.stable_count = 0
        self.empty_count = 0
        self.captured_areas = []
        self.captured_imgs = []
        self.captured_mixed = []
        self.api_tracker = {"calls": 0, "success": 0, "errors": 0, "last_error": "", "mixed_count": 0}

    def update_params(self, model, conf_val, blur_thresh, reject_edge, use_vision_api):
        with self.lock:
            self.model = model
            self.conf_val = conf_val
            self.blur_thresh = blur_thresh
            self.reject_edge = reject_edge
            self.use_vision_api = use_vision_api

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        with self.lock:
            mdl = self.model
            c_val = self.conf_val
            b_th = self.blur_thresh
            r_edge = self.reject_edge
            u_vis = self.use_vision_api

        if mdl is None:
            return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

        ann_rgb, areas, is_edge, boxes, has_mix = analyze_frame(
            img_bgr, mdl, c_val, use_vision_api=False,
            reject_edge_tray=r_edge, api_tracker=self.api_tracker,
        )
        out_bgr = cv2.cvtColor(ann_rgb, cv2.COLOR_RGB2BGR)
        sharp = compute_roi_sharpness(img_bgr, boxes)
        total_food = sum(areas.values()) if areas else 0.0

        with self.lock:
            if self.state == "READY":
                if total_food >= 1.5 and sharp >= b_th and not is_edge:
                    self.stable_count += 1
                    if self.stable_count >= 5:
                        if u_vis:
                            ann_rgb, areas, is_edge, boxes, has_mix = analyze_frame(
                                img_bgr, mdl, c_val, use_vision_api=True,
                                reject_edge_tray=r_edge, api_tracker=self.api_tracker,
                            )
                        if areas and not is_edge:
                            self.captured_areas.append(areas)
                            self.captured_imgs.append(ann_rgb)
                            self.captured_mixed.append(has_mix)
                            self.state = "LOCKED"
                            self.stable_count = 0
                            self.empty_count = 0
                else:
                    self.stable_count = 0
            else:
                if total_food < 1.0:
                    self.empty_count += 1
                    if self.empty_count >= 5:
                        self.state = "READY"
                        self.empty_count = 0
                else:
                    self.empty_count = 0

            cnt = len(self.captured_areas)
            st_txt = f"DA LUU TAM: {cnt} KHAY | {'SAN SANG QUET' if self.state == 'READY' else 'RUT KHAY DE QUET TIEP'}"

        cv2.rectangle(out_bgr, (8, 8), (520, 42), (15, 23, 42), -1)
        cv2.putText(out_bgr, st_txt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (52, 211, 153), 2)
        return av.VideoFrame.from_ndarray(out_bgr, format="bgr24")


# ==================== KHOI TAO MO HINH & DU LIEU ====================
model, model_err = load_model_safe("best.pt")
baseline, gram_factors, baseline_ready = load_calibration()

# ==================== SIDEBAR: VAN HANH vs QUAN TRI ====================
with st.sidebar:
    st.markdown(
        '<div class="sb-brand">'
        '<div class="sb-brand-title">🥗 NutriLens AI</div>'
        '<div class="sb-brand-sub">Giám sát khẩu phần &amp; dinh dưỡng bán trú – nội trú</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    ui_role = st.radio(
        "Chế độ giao diện",
        ["🧑‍🍳 Vận hành (Nhà ăn)", "🛠️ Quản trị (Kỹ thuật & Hiệu chuẩn)"],
        index=0,
    )
    is_admin = ui_role.startswith("🛠️")

    st.divider()
    if is_admin:
        st.markdown('<div class="sb-section-title">⚙️ Tham số nhận diện AI</div>', unsafe_allow_html=True)
        conf_val = st.slider("Ngưỡng tin cậy YOLO (conf)", 0.10, 0.90, CONF_DEFAULT, 0.05)
        blur_thresh = st.slider("Ngưỡng lọc mờ vùng khay", 5.0, 120.0, 30.0, 5.0)
        sim_thresh = st.slider("Ngưỡng chống trùng vùng khay", 0.60, 0.99, 0.80, 0.01)
        reject_edge = st.checkbox("Lọc khay chạm mép khung hình", value=True)
        use_vision_api = st.checkbox(
            f"Gemini Vision kiểm tra chéo (tối đa {MAX_SESSION_API_CALLS} lần/lượt)",
            value=(client is not None),
            disabled=(client is None),
        )

        st.divider()
        st.markdown('<div class="sb-section-title">⚖️ Định mức chuẩn &amp; Hiệu chuẩn cân</div>', unsafe_allow_html=True)
        st.caption("Nhập diện tích chuẩn (% khung) và hệ số quy đổi khối lượng (gram / 1% diện tích sau khi cân mẫu).")

        new_base = {}
        new_grams = {}
        for g in STANDARD_GROUPS:
            c_b, c_g = st.columns(2)
            with c_b:
                new_base[g] = st.number_input(
                    f"Chuẩn {GROUP_LABELS_VI[g]} (%)",
                    min_value=0.0, max_value=100.0,
                    value=float(baseline[g]), step=0.5,
                    key=f"sb_b_{g}",
                )
            with c_g:
                new_grams[g] = st.number_input(
                    f"Gram / 1% {g}",
                    min_value=0.5, max_value=150.0,
                    value=float(gram_factors[g]), step=0.5,
                    key=f"sb_g_{g}",
                )

        if st.button("Lưu Cấu hình Chuẩn & Hệ số cân", type="primary"):
            save_calibration(new_base, new_grams)
            st.success("Đã lưu cấu hình hiệu chuẩn!")
            st.rerun()
    else:
        conf_val = CONF_DEFAULT
        blur_thresh = 30.0
        sim_thresh = 0.80
        reject_edge = True
        use_vision_api = st.checkbox(
            "Bật AI kiểm tra chéo món hỗn hợp",
            value=(client is not None),
            disabled=(client is None),
        )
        st.info("Đang ở **Chế độ Vận hành** tinh gọn. Chuyển sang **Chế độ Quản trị** ở trên để hiệu chuẩn Baseline, cân điện tử và tham số AI.")

# ==================== HEADER & THANH TRANG THAI HE THONG ====================
st.markdown(
    '<div class="nl-hero">'
    '<h1 class="nl-hero-title">🥗 NutriLens AI</h1>'
    '<p class="nl-hero-sub">Hệ thống thị giác máy tính giám sát định mức khẩu phần, ước lượng khối lượng &amp; cảnh báo lãng phí thực phẩm bán trú – nội trú</p>'
    '</div>',
    unsafe_allow_html=True,
)

history_all = load_history()
yolo_chip = ("✅ YOLOv8: Sẵn sàng", "nl-sys-ok") if model is not None else ("❌ YOLOv8: Thiếu best.pt", "nl-sys-err")
cam_chip = ("📷 Camera / Webcam: Sẵn sàng", "nl-sys-ok")
api_chip = (
    ("✅ Gemini Vision: Sẵn sàng", "nl-sys-ok")
    if (client is not None and use_vision_api)
    else ("⚪ Gemini Vision: Tắt / Chưa nạp Key", "nl-sys-warn")
)
base_chip = ("✅ Baseline: Đã hiệu chuẩn", "nl-sys-ok") if baseline_ready else ("⚠️ Baseline: Chưa thiết lập", "nl-sys-warn")
data_chip = (f"🗂️ Dữ liệu: {len(history_all)} lượt lưu", "nl-sys-ok") if history_all else ("🗂️ Dữ liệu: Trống", "")

sys_items_html = "".join(
    f'<span class="nl-sys-item {cls}">{html.escape(txt)}</span>'
    for txt, cls in [yolo_chip, cam_chip, api_chip, base_chip, data_chip]
)
st.markdown(f'<div class="nl-sysbar">{sys_items_html}</div>', unsafe_allow_html=True)

if model_err:
    st.error(f"Lỗi khởi động hệ thống: {model_err} Hãy kiểm tra lại tệp `best.pt` trước khi quét.")
    st.stop()

tab_scan, tab_log, tab_detail = st.tabs([
    "📷 Quét & Lưu ca ăn",
    "📊 Cảnh báo & Báo cáo ca ăn",
    "🖼️ Kiểm chứng chi tiết từng khay",
])

# ==================== TAB 1: QUET & LUU ====================
with tab_scan:
    with st.container(border=True):
        render_section_header("Thông tin ca ăn", "Ghi nhận chính xác thời điểm để ghép cặp đối chiếu")
        c1, c2, c3 = st.columns(3)
        with c1:
            selected_date = st.date_input("Ngày ăn", value=date.today())
            ngay_str = selected_date.strftime("%d/%m/%Y")
        with c2:
            bua_str = st.selectbox("Bữa ăn", ["Bữa sáng", "Bữa trưa", "Bữa tối"], index=1)
        with c3:
            loai_str = st.selectbox("Thời điểm quét", ["Khay trước ăn", "Khay sau ăn"])

    with st.container(border=True):
        render_section_header("Thu nhận & Phân tích hình ảnh", "Áp dụng đồng bộ bộ lọc ROI độ nét, chạm mép và chống trùng")
        input_mode = st.radio(
            "Nguồn dữ liệu",
            ["Tải ảnh / Video có sẵn", "Camera trực tiếp / Webcam"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_mode == "Tải ảnh / Video có sẵn":
            video_mode = st.radio(
                "Kịch bản quay video",
                [
                    "Quay cố định đưa khay vào – rút ra (Khuyên dùng)",
                    "Quay lia camera qua nhiều khay",
                ],
                horizontal=True,
            )
            uploaded = st.file_uploader(
                "Chọn tệp ảnh hoặc video ca ăn",
                type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov", "mkv"],
            )
            if uploaded is not None and st.button("🚀 Phân tích & Lưu dữ liệu", type="primary"):
                ext = os.path.splitext(uploaded.name)[1].lower()
                area_list, annotated_imgs, mixed_flags = [], [], []
                stats = {"blur": 0, "edge": 0, "dup": 0}
                api_tracker = {"calls": 0, "success": 0, "errors": 0, "last_error": "", "mixed_count": 0}

                if ext in {".jpg", ".jpeg", ".png", ".webp"}:
                    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
                    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    if frame_bgr is not None:
                        ann_rgb, areas, is_edge, boxes, has_mix = analyze_frame(
                            frame_bgr, model, conf_val, use_vision_api,
                            reject_edge_tray=reject_edge, api_tracker=api_tracker,
                        )
                        if is_edge:
                            stats["edge"] += 1
                        elif areas:
                            if compute_roi_sharpness(frame_bgr, boxes) < blur_thresh:
                                stats["blur"] += 1
                            else:
                                area_list.append(areas)
                                annotated_imgs.append(ann_rgb)
                                mixed_flags.append(has_mix)
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_f:
                        tmp_f.write(uploaded.read())
                        tmp_path = tmp_f.name
                    cap = cv2.VideoCapture(tmp_path)
                    try:
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        is_static_mode = video_mode.startswith("Quay cố định")
                        step = max(1, int(fps // 5)) if (is_static_mode and fps > 0) else (max(1, int(fps // 3)) if fps > 0 else 6)

                        vid_state = "READY"
                        stable_count = 0
                        empty_count = 0
                        last_hist = None
                        frame_idx = 0
                        prog = st.progress(0)

                        while True:
                            ret, frame_bgr = cap.read()
                            if not ret or frame_bgr is None:
                                break
                            if frame_idx % step == 0:
                                ann_rgb, areas, is_edge, boxes, has_mix = analyze_frame(
                                    frame_bgr, model, conf_val, use_vision_api=False,
                                    reject_edge_tray=reject_edge, api_tracker=api_tracker,
                                )
                                sharp = compute_roi_sharpness(frame_bgr, boxes)
                                total_food = sum(areas.values()) if areas else 0.0

                                if is_static_mode:
                                    if vid_state == "READY":
                                        if total_food >= 1.5 and sharp >= blur_thresh and not is_edge:
                                            stable_count += 1
                                            if stable_count >= 2:
                                                if use_vision_api:
                                                    ann_rgb, areas, is_edge, boxes, has_mix = analyze_frame(
                                                        frame_bgr, model, conf_val, use_vision_api=True,
                                                        reject_edge_tray=reject_edge, api_tracker=api_tracker,
                                                    )
                                                if areas and not is_edge:
                                                    area_list.append(areas)
                                                    annotated_imgs.append(ann_rgb)
                                                    mixed_flags.append(has_mix)
                                                    vid_state = "LOCKED"
                                                    stable_count = 0
                                                    empty_count = 0
                                        else:
                                            if sharp < blur_thresh:
                                                stats["blur"] += 1
                                            if is_edge:
                                                stats["edge"] += 1
                                            stable_count = 0
                                    else:
                                        if total_food < 1.0:
                                            empty_count += 1
                                            if empty_count >= 2:
                                                vid_state = "READY"
                                                empty_count = 0
                                        else:
                                            empty_count = 0
                                            stats["dup"] += 1
                                else:
                                    if sharp < blur_thresh:
                                        stats["blur"] += 1
                                    elif is_edge:
                                        stats["edge"] += 1
                                    elif areas:
                                        cur_hist = compute_roi_histogram(frame_bgr, boxes)
                                        is_dup = False
                                        if last_hist is not None:
                                            sim = cv2.compareHist(last_hist, cur_hist, cv2.HISTCMP_CORREL)
                                            if sim >= sim_thresh:
                                                is_dup = True
                                        if is_dup:
                                            stats["dup"] += 1
                                        else:
                                            if use_vision_api:
                                                ann_rgb, areas, _, _, has_mix = analyze_frame(
                                                    frame_bgr, model, conf_val, use_vision_api=True,
                                                    reject_edge_tray=False, api_tracker=api_tracker,
                                                )
                                            area_list.append(areas)
                                            annotated_imgs.append(ann_rgb)
                                            mixed_flags.append(has_mix)
                                            last_hist = cur_hist

                                if total_frames > 0:
                                    prog.progress(min(1.0, frame_idx / total_frames))
                            frame_idx += 1
                        prog.progress(1.0)
                    finally:
                        cap.release()
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)

                if api_tracker["mixed_count"] > 0:
                    st.info(
                        f"Lưu ý dinh dưỡng: Phát hiện **{api_tracker['mixed_count']}** vùng món ăn hỗn hợp (rau củ xào thịt), "
                        "hệ thống đã phân bổ tỉ trọng và gắn cờ để kiểm chứng."
                    )

                if area_list:
                    try:
                        rec = save_session(
                            ngay_str, bua_str, loai_str,
                            area_list, annotated_imgs, mixed_flags,
                            api_tracker, use_vision_api,
                        )
                        st.success(
                            f"Đã lưu thành công **{len(area_list)} khay** cho ca **{ngay_str} — {bua_str} ({loai_str})** "
                            f"(Loại bỏ: {stats['blur']} mờ, {stats['edge']} chạm mép, {stats['dup']} trùng)."
                        )
                        scan_cards = []
                        for g in STANDARD_GROUPS:
                            est_g = round(rec[g] * gram_factors[g], 1)
                            scan_cards.append({
                                "label": GROUP_LABELS_VI[g],
                                "value": f"{rec[g]:.2f}% (~{est_g}g)",
                                "sub": f"Hệ số chuẩn: {gram_factors[g]}g / 1%",
                                "icon": GROUP_ICONS[g],
                                "tone": "ok" if rec[g] >= MIN_COMPARE_AREA else "default",
                            })
                        render_kpi_grid(scan_cards)

                        n_prev = min(4, len(annotated_imgs))
                        prev_idx = sorted(set(np.linspace(0, len(annotated_imgs) - 1, n_prev, dtype=int)))
                        cols = st.columns(len(prev_idx))
                        for c_i, p_i in enumerate(prev_idx):
                            with cols[c_i]:
                                st.image(annotated_imgs[p_i], caption=f"Khay #{p_i + 1}", width="stretch")
                    except ValueError as err:
                        st.error(f"Lỗi kiểm tra hợp lệ dữ liệu: {err}")
                else:
                    st.warning(
                        f"Không thu được khay hợp lệ nào (Bỏ qua: {stats['blur']} mờ, {stats['edge']} chạm mép, {stats['dup']} trùng)."
                    )
        else:
            cam_submode = st.radio(
                "Chế độ thiết bị quay",
                [
                    "Webcam / Camera quay tự động liên tục (WebRTC)",
                    "Camera chụp từng khay thủ công",
                ],
                horizontal=True,
            )

            if cam_submode == "Webcam / Camera quay tự động liên tục (WebRTC)":
                st.info(
                    "Bấm nút **SELECT DEVICE** ở góc khung video để chọn đúng **HIKVISION / USB Camera**, sau đó bấm **START**. "
                    "Đưa khay cơm vào giữ yên ~1 giây hệ thống sẽ tự động bắt hình (không cần bấm tay). "
                    "Quét xong bấm **STOP** rồi bấm **📥 Lấy dữ liệu vừa quét từ Webcam** để kiểm tra và lưu."
                )

                ctx = webrtc_streamer(
                    key="nutrilens-webrtc",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                    video_processor_factory=NutriLensWebRTCProcessor,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )

                if ctx.video_processor:
                    ctx.video_processor.update_params(model, conf_val, blur_thresh, reject_edge, use_vision_api)
                    if st.button("📥 Lấy dữ liệu vừa quét từ Webcam", type="primary"):
                        with ctx.video_processor.lock:
                            new_a = list(ctx.video_processor.captured_areas)
                            new_i = list(ctx.video_processor.captured_imgs)
                            new_m = list(ctx.video_processor.captured_mixed)
                            ctx.video_processor.captured_areas.clear()
                            ctx.video_processor.captured_imgs.clear()
                            ctx.video_processor.captured_mixed.clear()
                            st.session_state.cam_api_tracker = dict(ctx.video_processor.api_tracker)
                        if new_a:
                            st.session_state.cam_areas.extend(new_a)
                            st.session_state.cam_imgs.extend(new_i)
                            st.session_state.cam_mixed_flags.extend(new_m)
                            st.rerun()
                        else:
                            st.warning("Chưa có khay mới nào được bắt tự động trong luồng Webcam.")
            else:
                st.info(
                    "Đặt khay vào giữa khung hình -> bấm **Take Photo** -> bấm **➕ Phân tích & Thêm khay này**. "
                    "Chụp xong hết thì bấm **💾 Lưu toàn bộ khay Camera vào Nhật ký**."
                )

                cam_photo = st.camera_input(
                    "Chụp ảnh khay cơm",
                    key=f"web_cam_{st.session_state.cam_key}",
                )

                if cam_photo is not None:
                    if st.button("➕ Phân tích & Thêm khay này", type="primary"):
                        file_bytes = np.asarray(bytearray(cam_photo.getvalue()), dtype=np.uint8)
                        frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                        if frame_bgr is not None:
                            ann_rgb, areas, is_edge, boxes, has_mix = analyze_frame(
                                frame_bgr, model, conf_val, use_vision_api=use_vision_api,
                                reject_edge_tray=reject_edge, api_tracker=st.session_state.cam_api_tracker,
                            )
                            if is_edge:
                                st.warning("Khay đang chạm mép khung hình — vui lòng đặt khay vào giữa và chụp lại.")
                            elif not areas:
                                st.warning("Không nhận diện được món ăn nào trên ảnh vừa chụp.")
                            elif compute_roi_sharpness(frame_bgr, boxes) < blur_thresh:
                                st.warning("Ảnh hơi mờ — vui lòng giữ chắc tay và chụp lại.")
                            else:
                                st.session_state.cam_areas.append(areas)
                                st.session_state.cam_imgs.append(ann_rgb)
                                st.session_state.cam_mixed_flags.append(has_mix)
                                st.session_state.cam_key += 1
                                st.rerun()

            if st.session_state.cam_areas:
                st.success(f"Đang giữ tạm **{len(st.session_state.cam_areas)} khay** từ Camera / Webcam.")
                n_prev = min(4, len(st.session_state.cam_imgs))
                prev_cols = st.columns(n_prev)
                for idx_c in range(n_prev):
                    img_idx = len(st.session_state.cam_imgs) - n_prev + idx_c
                    with prev_cols[idx_c]:
                        st.image(
                            st.session_state.cam_imgs[img_idx],
                            caption=f"Khay #{img_idx + 1}",
                            width="stretch",
                        )

                b1, b2 = st.columns(2)
                with b1:
                    if st.button("💾 Lưu toàn bộ khay Camera vào Nhật ký", type="primary"):
                        try:
                            save_session(
                                ngay_str, bua_str, loai_str,
                                st.session_state.cam_areas,
                                st.session_state.cam_imgs,
                                st.session_state.cam_mixed_flags,
                                st.session_state.cam_api_tracker,
                                use_vision_api,
                            )
                            st.success(f"Đã lưu **{len(st.session_state.cam_areas)} khay** vào ca {ngay_str} — {bua_str}!")
                            st.session_state.cam_areas = []
                            st.session_state.cam_imgs = []
                            st.session_state.cam_mixed_flags = []
                            st.session_state.cam_api_tracker = {
                                "calls": 0, "success": 0, "errors": 0, "last_error": "", "mixed_count": 0
                            }
                            st.session_state.cam_key += 1
                        except ValueError as err:
                            st.error(str(err))
                with b2:
                    if st.button("🗑️ Hủy danh sách tạm"):
                        st.session_state.cam_areas = []
                        st.session_state.cam_imgs = []
                        st.session_state.cam_mixed_flags = []
                        st.session_state.cam_key += 1
                        st.rerun()

# ==================== TAB 2: CANH BAO & BAO CAO CA AN ====================
with tab_log:
    baseline, gram_factors, baseline_ready = load_calibration()
    history = load_history()
    tray_details = load_tray_details()

    if not history:
        st.info("Chưa có dữ liệu ca ăn nào. Hãy chuyển sang mục **Quét & Lưu ca ăn** để nạp ảnh hoặc video trước.")
    else:
        meal_keys = []
        for row in history:
            key = f"{row['ngay']} - {row['bua']}"
            if key not in meal_keys:
                meal_keys.append(key)

        selected_meal = st.selectbox("Chọn Ngày & Bữa ăn cần giám sát", list(reversed(meal_keys)))
        meal_rows = [r for r in history if f"{r['ngay']} - {r['bua']}" == selected_meal]

        before_rows = [r for r in meal_rows if r["loai"] == "Khay trước ăn"]
        after_rows = [r for r in meal_rows if r["loai"] == "Khay sau ăn"]

        before_trays_latest = int(safe_float(before_rows[-1].get("so_khay_loc_duoc", 0))) if before_rows else 0
        after_trays_latest = int(safe_float(after_rows[-1].get("so_khay_loc_duoc", 0))) if after_rows else 0

        pair_confidence = "Chưa đủ cặp"
        pair_note = "Cần cả 2 lượt Trước ăn & Sau ăn"
        if before_rows and after_rows:
            if before_trays_latest > 0 and after_trays_latest > 0:
                diff_ratio = abs(before_trays_latest - after_trays_latest) / max(before_trays_latest, after_trays_latest)
                if diff_ratio <= 0.20:
                    pair_confidence = "Tin cậy cao"
                    pair_note = f"Khớp quy mô ({before_trays_latest} trước / {after_trays_latest} sau)"
                else:
                    pair_confidence = "Cần lưu ý (Lệch mẫu)"
                    pair_note = f"Chênh lệch số khay ({before_trays_latest} trước vs {after_trays_latest} sau)"

        total_pct_val = None
        protein_pct_val = None
        if before_rows and baseline_ready:
            b_latest = before_rows[-1]
            t_base, t_act = 0.0, 0.0
            for g in STANDARD_GROUPS:
                bv = safe_float(baseline.get(g, 0.0))
                av = safe_float(b_latest.get(g, 0.0))
                if bv >= MIN_COMPARE_AREA:
                    t_base += bv
                    t_act += av
            if t_base > 0:
                total_pct_val = round((t_act / t_base) * 100.0, 1)
            p_base = safe_float(baseline.get("protein", 0.0))
            p_act = safe_float(b_latest.get("protein", 0.0))
            if p_base >= MIN_COMPARE_AREA:
                protein_pct_val = round((p_act / p_base) * 100.0, 1)

        top_waste_val = None
        top_waste_grp = ""
        anomaly_groups = []
        waste_alerts = []

        if before_rows and after_rows:
            b_latest = before_rows[-1]
            a_latest = after_rows[-1]
            valid_wastes = []
            for g in STANDARD_GROUPS:
                bv = safe_float(b_latest.get(g, 0.0))
                av = safe_float(a_latest.get(g, 0.0))
                if bv >= MIN_COMPARE_AREA:
                    raw_w = round((av / bv) * 100.0, 1)
                    if raw_w > 110.0:
                        anomaly_groups.append((GROUP_LABELS_VI[g], raw_w))
                    else:
                        valid_wastes.append((GROUP_LABELS_VI[g], raw_w))
                        if raw_w > 35.0:
                            waste_alerts.append((g, raw_w))
            if valid_wastes:
                top_waste_grp, top_waste_val = max(valid_wastes, key=lambda x: x[1])

        kpi_cards = [
            {
                "label": "Quy mô mẫu lượt mới nhất",
                "value": f"{before_trays_latest} trước / {after_trays_latest} sau",
                "sub": f"{pair_confidence} • {len(meal_rows)} lượt ghi trong ca",
                "icon": "🍱",
                "tone": "ok" if pair_confidence == "Tin cậy cao" else "warn",
            },
            {
                "label": "Đạt chuẩn tổng khẩu phần",
                "value": f"{total_pct_val:.1f}%" if total_pct_val is not None else "Chưa đủ dữ liệu",
                "sub": "Đối chiếu Baseline (≥ 80%)" if total_pct_val is not None else "Cần đặt Baseline hợp lệ",
                "icon": "⚖️",
                "tone": "danger" if (total_pct_val is not None and total_pct_val < 80.0) else ("ok" if total_pct_val is not None else "warn"),
            },
            {
                "label": "Đạt chuẩn nhóm Đạm",
                "value": f"{protein_pct_val:.1f}%" if protein_pct_val is not None else "Chưa đủ dữ liệu",
                "sub": "Chống thiếu hụt đạm (≥ 80%)" if protein_pct_val is not None else "Cần đặt Baseline hợp lệ",
                "icon": "🍗",
                "tone": "danger" if (protein_pct_val is not None and protein_pct_val < 80.0) else ("ok" if protein_pct_val is not None else "warn"),
            },
            {
                "label": "Tỉ lệ bỏ thừa cao nhất",
                "value": f"{top_waste_val:.1f}%" if top_waste_val is not None else "Chưa đủ dữ liệu",
                "sub": f"Nhóm: {top_waste_grp}" if top_waste_val is not None else pair_note,
                "icon": "♻️",
                "tone": "danger" if (top_waste_val is not None and top_waste_val > 35.0) else ("ok" if top_waste_val is not None else "default"),
            },
        ]
        render_kpi_grid(kpi_cards)

        # --- TONG HOP CANH BAO ---
        with st.container(border=True):
            render_section_header("Tổng hợp Cảnh báo & Độ tin cậy dữ liệu", "Ưu tiên hiển thị các bất thường cần cán bộ nhà ăn xử lý")
            has_any_notice = False

            if before_rows and baseline_ready and total_pct_val is not None:
                if (protein_pct_val is not None and protein_pct_val < 80.0) or total_pct_val < 80.0:
                    has_any_notice = True
                    st.error(
                        f"**[CẢNH BÁO THIẾU HỤT ĐỊNH MỨC — Độ tin cậy cao]** Tổng khẩu phần đạt **{total_pct_val}%**, "
                        f"nhóm Protein đạt **{protein_pct_val}%** (< 80% so với Baseline)."
                    )

            if anomaly_groups:
                has_any_notice = True
                anom_txt = ", ".join(f"{name} ({pct}%)" for name, pct in anomaly_groups)
                st.warning(
                    f"**[DỮ LIỆU BẤT THƯỜNG — Loại khỏi kết luận lãng phí]** Ghi nhận diện tích sau ăn lớn hơn trước ăn vượt ngưỡng sai số ở: **{anom_txt}**. "
                    "Nguyên nhân có thể do lệch góc camera hoặc khay sau ăn không khớp đối tượng; vui lòng kiểm tra lại."
                )

            if waste_alerts:
                has_any_notice = True
                for grp, pct in waste_alerts:
                    msg_prefix = "**[CẢNH BÁO LÃNG PHÍ > 35%]**"
                    if grp == "chat_xo":
                        st.error(f"{msg_prefix} Nhóm **Chất xơ (Rau củ)** bỏ thừa **{pct}%**. Cần điều chỉnh định lượng hoặc cách chế biến.")
                    else:
                        st.warning(f"{msg_prefix} Nhóm **{GROUP_LABELS_VI[grp]}** bỏ thừa **{pct}%**.")

            if not has_any_notice:
                if before_rows and after_rows and baseline_ready:
                    st.success(f"Ca **{selected_meal}** ổn định: Khẩu phần đạt định mức chuẩn và không có nhóm món nào bỏ thừa vượt 35%.")
                else:
                    st.info("Chưa đủ điều kiện đối chiếu toàn diện (cần đủ Baseline, lượt Trước ăn và lượt Sau ăn hợp lệ).")

        # --- DOI CHIEU DINH MUC CHUAN & KHOI LUONG UOC TINH ---
        with st.container(border=True):
            render_section_header("Kiểm tra Định mức chuẩn & Khối lượng ước tính", "Quy đổi theo hệ số cân điện tử đã hiệu chuẩn")
            if not before_rows:
                st.warning("Chưa có lượt **Khay trước ăn** trong ca này.")
            else:
                b_rec = before_rows[-1]
                if st.button("📌 Đặt lượt 'Khay trước ăn' này làm Định mức chuẩn (Baseline)", type="primary"):
                    new_b = {g: safe_float(b_rec.get(g, 0.0)) for g in STANDARD_GROUPS}
                    if sum(new_b.values()) <= 0:
                        st.error("Không thể đặt Baseline vì tổng diện tích thức ăn bằng 0%.")
                    else:
                        save_calibration(new_b)
                        st.success("Đã cập nhật Định mức chuẩn thực tế của nhà ăn!")
                        st.rerun()

                if not baseline_ready:
                    st.info("Chưa có **Định mức chuẩn (Baseline)** hợp lệ. Hệ thống không tự mặc định 100%; hãy bấm nút phía trên để thiết lập chuẩn.")
                else:
                    std_rows_html = []
                    for g in STANDARD_GROUPS:
                        base_val = safe_float(baseline.get(g, 0.0))
                        act_val = safe_float(b_rec.get(g, 0.0))
                        est_gram = round(act_val * gram_factors[g], 1)
                        if base_val >= MIN_COMPARE_AREA:
                            pct_std = round((act_val / base_val) * 100.0, 1)
                            pct_str = f"<b>{pct_std:.1f}%</b>"
                            status_b = render_badge("Thiếu hụt (< 80%)", "danger") if pct_std < 80.0 else render_badge("Đạt chuẩn", "ok")
                        else:
                            pct_str = "Chưa đủ dữ liệu"
                            status_b = render_badge("Không áp dụng", "neutral")

                        std_rows_html.append([
                            f"{GROUP_ICONS[g]} <b>{html.escape(GROUP_LABELS_VI[g])}</b>",
                            f"{base_val:.2f}%",
                            f"{act_val:.2f}% (~{est_gram}g)",
                            pct_str,
                            status_b,
                        ])
                    render_html_table(
                        ["Nhóm dinh dưỡng", "Định mức chuẩn", "Thực tế & Ước tính (g)", "Mức đạt chuẩn", "Đánh giá"],
                        std_rows_html,
                    )

        # --- SO SANH TRUOC AN VS SAU AN ---
        with st.container(border=True):
            render_section_header("Phân tích Tiêu thụ & Lãng phí (Trước ăn vs Sau ăn)", "Không giới hạn trần 100% để phát hiện sai lệch dữ liệu")
            if not before_rows or not after_rows:
                st.warning("Cần đủ cả lượt **Khay trước ăn** và **Khay sau ăn** trong ca để so sánh.")
            else:
                b_rec = before_rows[-1]
                a_rec = after_rows[-1]
                comp_rows_html = []
                chart_rows = []

                for g in STANDARD_GROUPS:
                    b_val = safe_float(b_rec.get(g, 0.0))
                    a_val = safe_float(a_rec.get(g, 0.0))
                    base_val = safe_float(baseline.get(g, 0.0)) if baseline_ready else 0.0

                    if b_val >= MIN_COMPARE_AREA:
                        raw_leftover = round((a_val / b_val) * 100.0, 1)
                        if raw_leftover > 110.0:
                            leftover_str = f"<b>{raw_leftover:.1f}%</b>"
                            eaten_str = "Bất thường"
                            status_b = render_badge("Dữ liệu bất thường", "warn")
                        else:
                            eaten_pct = round(max(0.0, 100.0 - raw_leftover), 1)
                            leftover_str = f"<b>{raw_leftover:.1f}%</b>"
                            eaten_str = f"{eaten_pct:.1f}%"
                            if raw_leftover > 35.0:
                                status_b = render_badge("Bỏ thừa cao (> 35%)", "danger" if g == "chat_xo" else "warn")
                            else:
                                status_b = render_badge("Tiêu thụ tốt", "ok")
                    else:
                        leftover_str = "Chưa đủ dữ liệu"
                        eaten_str = "—"
                        status_b = render_badge("Không ghi nhận", "neutral")

                    comp_rows_html.append([
                        f"{GROUP_ICONS[g]} <b>{html.escape(GROUP_LABELS_VI[g])}</b>",
                        f"{b_val:.2f}% (~{round(b_val * gram_factors[g], 1)}g)",
                        f"{a_val:.2f}% (~{round(a_val * gram_factors[g], 1)}g)",
                        leftover_str,
                        eaten_str,
                        status_b,
                    ])

                    row_chart = {
                        "Nhóm món": GROUP_LABELS_VI[g],
                        "Thực tế trước ăn (%)": b_val,
                        "Còn lại sau ăn (%)": a_val,
                    }
                    if baseline_ready:
                        row_chart["Định mức chuẩn (%)"] = base_val
                    chart_rows.append(row_chart)

                chart_df = pd.DataFrame(chart_rows).set_index("Nhóm món")
                st.bar_chart(chart_df, height=320)
                render_html_table(
                    ["Nhóm dinh dưỡng", "Trước ăn", "Sau ăn", "Tỉ lệ còn lại", "Tỉ lệ đã ăn", "Trạng thái"],
                    comp_rows_html,
                )

                a_sid = a_rec.get("session_id", "")
                after_trays = [t for t in tray_details if t.get("session_id") == a_sid] if a_sid else []
                if after_trays and safe_float(b_rec.get("chat_xo", 0.0)) >= MIN_COMPARE_AREA:
                    b_veg = safe_float(b_rec.get("chat_xo", 0.0))
                    tray_veg_wastes = [round((safe_float(t.get("chat_xo", 0.0)) / b_veg) * 100.0, 1) for t in after_trays]
                    med_veg = round(statistics.median(tray_veg_wastes), 1)
                    high_waste_count = sum(1 for w in tray_veg_wastes if w > 35.0)
                    pct_trays_high = round((high_waste_count / len(tray_veg_wastes)) * 100.0, 1)
                    st.caption(
                        f"📈 Thống kê phân tán nhóm **Chất xơ** trên **{len(tray_veg_wastes)} khay sau ăn**: "
                        f"Trung vị bỏ thừa = **{med_veg}%** | Số khay bỏ thừa > 35% = **{high_waste_count}/{len(tray_veg_wastes)} khay ({pct_trays_high}%)**."
                    )

        # --- NHAT KY CAC LUOT QUET ---
        with st.container(border=True):
            render_section_header(f"Nhật ký các lượt quét trong ca: {selected_meal}", "Ghi nhận chi tiết tỉ lệ diện tích các nhóm dinh dưỡng")
            hist_rows_html = []
            for r in meal_rows:
                loai_badge = render_badge(r["loai"], "blue" if "trước" in r["loai"].lower() else "ok")
                gem_txt = r.get("gemini_status") or "—"
                hist_rows_html.append([
                    html.escape(r["thoi_gian"]),
                    loai_badge,
                    f"<b>{html.escape(str(r.get('so_khay_loc_duoc', '')))}</b>",
                    f"{safe_float(r['tinh_bot']):.2f}%",
                    f"{safe_float(r['protein']):.2f}%",
                    f"{safe_float(r['chat_xo']):.2f}%",
                    f"{safe_float(r['canh']):.2f}%",
                    html.escape(gem_txt),
                ])
            render_html_table(
                ["Thời gian", "Phân loại", "Số khay", "Tinh bột", "Protein", "Chất xơ", "Canh", "Gemini API"],
                hist_rows_html,
            )

        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            if history:
                df_hist_xlsx = pd.DataFrame(history)
                rename_hist = {
                    "session_id": "Mã phiên",
                    "ngay": "Ngày ăn",
                    "bua": "Bữa ăn",
                    "loai": "Thời điểm quét",
                    "so_khay_loc_duoc": "Số khay",
                    "thoi_gian": "Giờ lưu",
                    "tinh_bot": "Tinh bột (%)",
                    "protein": "Chất đạm (%)",
                    "chat_xo": "Chất xơ (%)",
                    "canh": "Canh (%)",
                    "gemini_status": "Trạng thái Gemini",
                }
                cols_keep_h = [c for c in rename_hist if c in df_hist_xlsx.columns]
                df_hist_xlsx = df_hist_xlsx[cols_keep_h].rename(columns=rename_hist)
                for num_c in ["Số khay", "Tinh bột (%)", "Chất đạm (%)", "Chất xơ (%)", "Canh (%)"]:
                    if num_c in df_hist_xlsx.columns:
                        df_hist_xlsx[num_c] = pd.to_numeric(df_hist_xlsx[num_c], errors="coerce").fillna(0)
                xlsx_hist_bytes = build_styled_excel_bytes(df_hist_xlsx, sheet_name="Tong_hop_ca_an")
                st.download_button(
                    "📥 Tải lịch sử tổng hợp theo ca (.XLSX)",
                    data=xlsx_hist_bytes,
                    file_name="nutrilens_tong_hop_ca_an.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        with c_dl2:
            if tray_details:
                df_tray_xlsx = pd.DataFrame(tray_details)
                rename_tray = {
                    "session_id": "Mã phiên",
                    "ngay": "Ngày ăn",
                    "bua": "Bữa ăn",
                    "loai": "Thời điểm quét",
                    "khay_so": "Khay số",
                    "tinh_bot": "Tinh bột (%)",
                    "protein": "Chất đạm (%)",
                    "chat_xo": "Chất xơ (%)",
                    "canh": "Canh (%)",
                }
                cols_keep_t = [c for c in rename_tray if c in df_tray_xlsx.columns]
                df_tray_xlsx = df_tray_xlsx[cols_keep_t].rename(columns=rename_tray)
                for num_c in ["Khay số", "Tinh bột (%)", "Chất đạm (%)", "Chất xơ (%)", "Canh (%)"]:
                    if num_c in df_tray_xlsx.columns:
                        df_tray_xlsx[num_c] = pd.to_numeric(df_tray_xlsx[num_c], errors="coerce").fillna(0)
                xlsx_tray_bytes = build_styled_excel_bytes(df_tray_xlsx, sheet_name="Chi_tiet_tung_khay")
                st.download_button(
                    "📥 Tải dữ liệu chi tiết từng khay (.XLSX)",
                    data=xlsx_tray_bytes,
                    file_name="nutrilens_chi_tiet_khay.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

# ==================== TAB 3: KIEM CHUNG CHI TIET ====================
with tab_detail:
    history = load_history()
    if not history:
        st.info("Chưa có dữ liệu hình ảnh lưu trữ.")
    else:
        with st.container(border=True):
            render_section_header("Kho lưu trữ & Kiểm chứng từng khay", "Đối chiếu trực quan khung nhận diện và số liệu riêng từng khay")
            session_options = [
                f"{r['ngay']} — {r['bua']} | {r['loai']} ({r['thoi_gian']}) [{r.get('so_khay_loc_duoc', 0)} khay]"
                for r in reversed(history)
            ]
            idx_sel = st.selectbox(
                "Chọn lượt quét cần kiểm chứng",
                range(len(session_options)),
                format_func=lambda i: session_options[i],
            )
            chosen_rec = list(reversed(history))[idx_sel]

            detail_cards = [
                {
                    "label": GROUP_LABELS_VI[g],
                    "value": f"{safe_float(chosen_rec.get(g, 0.0)):.2f}% (~{round(safe_float(chosen_rec.get(g, 0.0)) * gram_factors[g], 1)}g)",
                    "sub": f"Trung bình {chosen_rec.get('so_khay_loc_duoc', 0)} khay",
                    "icon": GROUP_ICONS[g],
                    "tone": "default",
                }
                for g in STANDARD_GROUPS
            ]
            render_kpi_grid(detail_cards)

            folder_name = chosen_rec.get("folder_anh") or ""
            folder_path = os.path.join(IMAGE_ROOT, folder_name) if folder_name else ""

            if not folder_path or not os.path.isdir(folder_path):
                st.warning("Không tìm thấy thư mục ảnh của lượt quét này trên máy.")
            else:
                img_files = sorted(
                    f for f in os.listdir(folder_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                )
                st.caption(f"📁 Thư mục: `{folder_path}` — Tổng cộng **{len(img_files)} ảnh**")
                cols = st.columns(3)
                for i, fname in enumerate(img_files):
                    with cols[i % 3]:
                        st.image(os.path.join(folder_path, fname), caption=fname, width="stretch")

# ==================== FOOTER ====================
st.markdown(
    '<div class="nl-footer">'
    '<div><strong>🥗 NutriLens AI</strong> — Giám sát định mức khẩu phần &amp; phòng chống lãng phí thực phẩm bán trú – nội trú</div>'
    '<div>YOLOv8 Pixel-Map &bull; ROI Quality Filter &bull; Gemini Vision Cross-Check</div>'
    '</div>',
    unsafe_allow_html=True,
)
