import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from modules.boolean_logic import evaluate_boolean, generate_truth_table
from modules.set_operation import filter_by_sets, get_set_info
from modules.matrix_process import build_matrix, normalize_matrix, weighted_score
from modules.spl_solver import solve_spl, get_weights_from_spl

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SPK Rekomendasi Makanan",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
#  CSS GLOBAL  (dark/light friendly — semua warna pakai var() atau rgba)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── hide default streamlit header padding ── */
.block-container { padding-top: 1.2rem !important; }

/* ══════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: #1e2a3a !important;
}
section[data-testid="stSidebar"] * {
    color: #e8edf2 !important;
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stMultiSelect label {
    color: #b0bec5 !important;
    font-size: 0.82rem !important;
}
.sidebar-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 0.6rem 0 1rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 1rem;
}
.sidebar-brand-icon {
    width: 42px; height: 42px; border-radius: 10px;
    background: #E8593C;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem;
}
.sidebar-brand-text { font-size: 0.9rem; font-weight: 700; line-height: 1.3; }
.sidebar-brand-sub  { font-size: 0.72rem; opacity: 0.6; }

.sidebar-section {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #607d8b !important;
    margin: 1.1rem 0 0.5rem; padding-bottom: 4px;
    border-bottom: 1px solid rgba(255,255,255,0.07);
}
.bool-formula-side {
    background: rgba(255,255,255,0.06);
    border-left: 3px solid #E8593C;
    border-radius: 6px; padding: 0.6rem 0.8rem;
    font-family: 'Courier New', monospace;
    font-size: 0.85rem; margin-top: 0.4rem;
}
.side-stat-row {
    display: flex; gap: 8px; margin-top: 0.5rem;
}
.side-stat {
    flex: 1; background: rgba(255,255,255,0.07);
    border-radius: 8px; padding: 8px 6px; text-align: center;
}
.side-stat-val { font-size: 1.2rem; font-weight: 700; }
.side-stat-lbl { font-size: 0.65rem; opacity: 0.6; }
.v-sangat { color: #2ed47a !important; }
.v-rekomen { color: #5b9cf6 !important; }
.v-tidak   { color: #f76b6b !important; }

/* ══════════════════════════════════════════
   PAGE HEADER
══════════════════════════════════════════ */
.page-header {
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 1.2rem;
}
.page-header-icon {
    width: 48px; height: 48px; border-radius: 12px;
    background: linear-gradient(135deg,#E8593C,#f0874d);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.5rem; flex-shrink: 0;
}
.page-header-title  { font-size: 1.4rem; font-weight: 700; color: var(--text-color); }
.page-header-sub    { font-size: 0.82rem; opacity: 0.55; color: var(--text-color); }

/* ══════════════════════════════════════════
   METRIC CARDS (top row)
══════════════════════════════════════════ */
.kpi-card {
    border-radius: 12px;
    padding: 1rem 1.2rem;
    border: 1px solid rgba(128,128,128,0.15);
    background: rgba(128,128,128,0.04);
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 1rem;
}
.kpi-icon {
    width: 46px; height: 46px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem; flex-shrink: 0;
}
.kpi-icon-total  { background: rgba(89,135,232,0.15); }
.kpi-icon-sangat { background: rgba(46,212,122,0.15); }
.kpi-icon-rekomen{ background: rgba(89,135,232,0.15); }
.kpi-icon-tidak  { background: rgba(247,107,107,0.15); }
.kpi-val  { font-size: 1.6rem; font-weight: 700; color: var(--text-color); line-height: 1; }
.kpi-lbl  { font-size: 0.75rem; opacity: 0.55; color: var(--text-color); margin-top: 2px; }

/* ══════════════════════════════════════════
   SECTION HEADING  (mirip gambar referensi)
══════════════════════════════════════════ */
.sec-heading {
    display: flex; align-items: center; gap: 8px;
    font-size: 1rem; font-weight: 700;
    color: var(--text-color);
    padding: 0.7rem 1rem;
    background: rgba(89,135,232,0.10);
    border-left: 4px solid #5987E8;
    border-radius: 0 8px 8px 0;
    margin: 1.2rem 0 0.8rem;
}

/* ══════════════════════════════════════════
   RECOMMENDATION CARD
══════════════════════════════════════════ */
.rec-card {
    border-radius: 12px;
    border: 1.5px solid rgba(128,128,128,0.2);
    background: rgba(128,128,128,0.03);
    padding: 1rem 1.1rem 0.9rem;
    margin-bottom: 1rem;
    transition: box-shadow .2s;
}
.rec-card-sangat  { border-color: #2ed47a; background: rgba(46,212,122,0.05); }
.rec-card-rekomen { border-color: #5b9cf6; background: rgba(91,156,246,0.05); }
.rec-card-tidak   { border-color: rgba(128,128,128,0.3); background: rgba(128,128,128,0.03); }

.rec-header { display: flex; justify-content: space-between; align-items: flex-start; }
.rec-nama   { font-size: 0.97rem; font-weight: 700; color: var(--text-color); }
.rec-kat    {
    display: inline-block; padding: 2px 9px;
    border-radius: 20px; font-size: 0.7rem; font-weight: 600;
    background: rgba(89,135,232,0.15); color: #5987E8;
    margin-top: 3px;
}

/* progress bar kecocokan */
.match-wrap  { margin: 0.6rem 0 0.3rem; }
.match-label { display: flex; justify-content: space-between;
               font-size: 0.75rem; opacity: 0.65;
               color: var(--text-color); margin-bottom: 4px; }
.match-bar-bg {
    height: 7px; border-radius: 4px;
    background: rgba(128,128,128,0.15);
}
.match-bar-fill { height: 7px; border-radius: 4px; }
.fill-sangat  { background: linear-gradient(90deg,#2ed47a,#1aaf5d); }
.fill-rekomen { background: linear-gradient(90deg,#5b9cf6,#2d6fd4); }
.fill-tidak   { background: rgba(128,128,128,0.35); }

/* stat chips di kartu */
.chip-row  { display: flex; gap: 6px; margin: 0.55rem 0; flex-wrap: wrap; }
.chip {
    flex: 1; min-width: 60px;
    background: rgba(128,128,128,0.09);
    border-radius: 8px; padding: 5px 4px; text-align: center;
}
.chip-val { font-size: 0.88rem; font-weight: 700; color: var(--text-color); }
.chip-lbl { font-size: 0.65rem; opacity: 0.5; color: var(--text-color); }
.cv-green { color: #2ed47a !important; }
.cv-red   { color: #f76b6b !important; }
.cv-blue  { color: #5b9cf6 !important; }

/* boolean badge row */
.b-row {
    display: flex; align-items: center; gap: 4px;
    font-size: 0.78rem; color: var(--text-color);
    margin: 0.3rem 0 0.5rem; flex-wrap: wrap;
}
.b1 {
    width: 20px; height: 20px; border-radius: 4px;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.75rem;
    background: rgba(46,212,122,0.2); color: #2ed47a;
    border: 1px solid #2ed47a; flex-shrink: 0;
}
.b0 {
    width: 20px; height: 20px; border-radius: 4px;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.75rem;
    background: rgba(247,107,107,0.15); color: #f76b6b;
    border: 1px solid #f76b6b; flex-shrink: 0;
}
.b-dim { opacity: 0.55; }

/* status pill */
.pill {
    display: inline-block; padding: 4px 12px;
    border-radius: 20px; font-size: 0.75rem; font-weight: 700;
    margin-top: 6px;
}
.pill-sangat  { background: #2ed47a; color: #fff; }
.pill-rekomen { background: transparent; color: #5b9cf6; border: 1.5px solid #5b9cf6; }
.pill-tidak   { background: transparent; color: #f76b6b; border: 1.5px solid #f76b6b; }

/* penjelasan otomatis */
.auto-explain {
    font-size: 0.73rem; opacity: 0.60;
    color: var(--text-color); font-style: italic;
    margin-top: 4px; line-height: 1.4;
}

/* ══════════════════════════════════════════
   MATH CONTENT BOXES
══════════════════════════════════════════ */
.math-box {
    background: rgba(89,135,232,0.08);
    border-left: 4px solid #5987E8;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-family: 'Courier New', monospace;
    font-size: 0.88rem;
    color: var(--text-color);
    margin: 0.6rem 0;
}
.info-box {
    background: rgba(46,212,122,0.07);
    border-left: 4px solid #2ed47a;
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 1rem;
    font-size: 0.85rem;
    color: var(--text-color);
    margin: 0.6rem 0;
    line-height: 1.6;
}

/* ══════════════════════════════════════════
   TABLE STYLING
══════════════════════════════════════════ */
.styled-table {
    width: 100%; border-collapse: collapse;
    font-size: 0.84rem; color: var(--text-color);
}
.styled-table thead th {
    background: #5987E8; color: #fff;
    padding: 8px 12px; text-align: center;
    font-weight: 600;
}
.styled-table tbody td {
    padding: 7px 12px; text-align: center;
    border-bottom: 1px solid rgba(128,128,128,0.12);
}
.styled-table tbody tr:hover {
    background: rgba(89,135,232,0.06);
}
.td-yes { color: #2ed47a; font-weight: 700; }
.td-no  { color: #f76b6b; font-weight: 700; }

/* ══════════════════════════════════════════
   FLOW STEPS
══════════════════════════════════════════ */
.flow-wrap {
    display: flex; flex-wrap: wrap; gap: 6px;
    align-items: center; justify-content: center;
    margin: 1rem 0;
}
.flow-step {
    background: rgba(89,135,232,0.12);
    border: 1px solid rgba(89,135,232,0.3);
    border-radius: 8px; padding: 6px 14px;
    font-size: 0.78rem; font-weight: 600;
    color: var(--text-color); text-align: center;
}
.flow-arrow { font-size: 1rem; opacity: 0.4; color: var(--text-color); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  DATA
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(__file__)
    return pd.read_csv(os.path.join(base, "data", "makanan.csv"))

df = load_data()


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER: skor → persen & tingkat
# ─────────────────────────────────────────────────────────────────────────────
def skor_to_persen(s): return round(s * 100, 1)

def tingkat_from_persen(p):
    if p >= 70: return "sangat"
    if p >= 50: return "rekomen"
    return "tidak"

def pill_label(t):
    return {"sangat": "⭐ Sangat Direkomendasikan",
            "rekomen": "✅ Direkomendasikan",
            "tidak":   "❌ Tidak Direkomendasikan"}[t]

def auto_explain(row, budget, jarak, min_rating):
    parts = []
    if row["B"] == 1: parts.append("harga sesuai budget")
    else:             parts.append("harga melebihi budget")
    if row["J"] == 1: parts.append("lokasi cukup dekat")
    else:             parts.append("lokasi agak jauh")
    if row["R"] == 1: parts.append("rating tinggi")
    else:             parts.append("rating di bawah minimal")
    return "Menu ini: " + ", ".join(parts) + "."


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-brand-icon">🍽️</div>
      <div>
        <div class="sidebar-brand-text">SPK Rekomendasi Makanan</div>
        <div class="sidebar-brand-sub">Matematika Terapan · Kelompok 6</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">🎯 Preferensi Pengguna</div>', unsafe_allow_html=True)
    budget     = st.slider("💰 Budget Maks / Porsi (Rp)", 5000, 80000, 30000, step=1000, format="Rp %d")
    jarak      = st.slider("📍 Jarak Maksimal (meter)", 100, 2000, 500, step=50)
    min_rating = st.slider("⭐ Rating Minimal", 1.0, 5.0, 4.0, step=0.1)

    st.markdown('<div class="sidebar-section">⚖️ Bobot Prioritas (SPL)</div>', unsafe_allow_html=True)
    w_budget = st.slider("Bobot Budget",  1, 10, 5)
    w_jarak  = st.slider("Bobot Jarak",   1, 10, 3)
    w_rating = st.slider("Bobot Rating",  1, 10, 4)

    st.markdown('<div class="sidebar-section">🏷️ Filter Kategori</div>', unsafe_allow_html=True)
    all_cats      = sorted(df["kategori"].unique().tolist())
    selected_cats = st.multiselect("Pilih kategori:", all_cats, default=all_cats)

    st.markdown('<div class="sidebar-section">📌 Model Boolean</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="bool-formula-side">
      F(B, J, R) = B ∧ (J ∨ R)<br>
      <span style="opacity:.6;font-size:.78rem">
        B = budget sesuai<br>
        J = jarak dekat<br>
        R = rating baik
      </span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  COMPUTE
# ─────────────────────────────────────────────────────────────────────────────
df_work = (df[df["kategori"].isin(selected_cats)].copy().reset_index(drop=True)
           if selected_cats else df.copy().reset_index(drop=True))

weights      = get_weights_from_spl(w_budget, w_jarak, w_rating)
M, _         = build_matrix(df_work)
M_norm       = normalize_matrix(M)
df_work["skor_akhir"] = weighted_score(M_norm, weights)
df_work["persen"]     = df_work["skor_akhir"].apply(skor_to_persen)

df_work["B"] = (df_work["harga"]  <= budget).astype(int)
df_work["J"] = (df_work["jarak"]  <= jarak ).astype(int)
df_work["R"] = (df_work["rating"] >= min_rating).astype(int)
df_work["F"] = df_work.apply(lambda r: evaluate_boolean(r["B"], r["J"], r["R"]), axis=1)

# tingkat hanya 3: sangat / rekomen / tidak  (berdasarkan Boolean + persen)
def get_tingkat(row):
    if row["F"] == 0:      return "tidak"
    if row["persen"] >= 70: return "sangat"
    return "rekomen"

df_work["tingkat"] = df_work.apply(get_tingkat, axis=1)

n_sangat  = (df_work["tingkat"] == "sangat").sum()
n_rekomen = (df_work["tingkat"] == "rekomen").sum()
n_tidak   = (df_work["tingkat"] == "tidak").sum()
avg_persen = df_work[df_work["F"]==1]["persen"].mean() if df_work["F"].sum() > 0 else 0


# ─────────────────────────────────────────────────────────────────────────────
#  PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <div class="page-header-icon">🍽️</div>
  <div>
    <div class="page-header-title">Sistem Pendukung Keputusan — Rekomendasi Makanan</div>
    <div class="page-header-sub">
      Berbasis Logika · Aljabar Boolean · Himpunan · Matriks · SPL
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  KPI ROW
# ─────────────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

def kpi_html(icon, icon_cls, val, lbl):
    return f"""
<div class="kpi-card">
  <div class="kpi-icon {icon_cls}">{icon}</div>
  <div><div class="kpi-val">{val}</div><div class="kpi-lbl">{lbl}</div></div>
</div>"""

with k1: st.markdown(kpi_html("🍽️","kpi-icon-total", len(df_work),"Total Menu"), unsafe_allow_html=True)
with k2: st.markdown(kpi_html("⭐","kpi-icon-sangat", n_sangat,   "Sangat Direkomendasikan"), unsafe_allow_html=True)
with k3: st.markdown(kpi_html("✅","kpi-icon-rekomen",n_rekomen,  "Direkomendasikan"), unsafe_allow_html=True)
with k4: st.markdown(kpi_html("❌","kpi-icon-tidak",  n_tidak,    "Tidak Direkomendasikan"), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Dashboard",
    "🔣 Boolean & Logika",
    "🔵 Himpunan",
    "🔢 Matriks",
    "📐 SPL & Bobot",
    "📊 Visualisasi"
])


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 1 — DASHBOARD / REKOMENDASI                         ║
# ╚═══════════════════════════════════════════════════════════╝
with tab1:

    # ── Alur Sistem ──────────────────────────────────────────
    st.markdown('<div class="sec-heading">📋 Alur Sistem Pendukung Keputusan</div>', unsafe_allow_html=True)
    steps = ["Input User","Seleksi Boolean","Operasi Himpunan",
             "Representasi Matriks","Normalisasi","Bobot SPL",
             "Hitung Skor","Konversi %","Ranking","Output"]
    flow_html = '<div class="flow-wrap">'
    for i, s in enumerate(steps):
        flow_html += f'<div class="flow-step">{s}</div>'
        if i < len(steps)-1:
            flow_html += '<div class="flow-arrow">→</div>'
    flow_html += '</div>'
    st.markdown(flow_html, unsafe_allow_html=True)

    # ── Helper render kartu ──────────────────────────────────
    def render_card(row):
        B, J, R, F = int(row["B"]), int(row["J"]), int(row["R"]), int(row["F"])
        persen = row["persen"]
        tk     = row["tingkat"]
        skor   = row["skor_akhir"]
        nama   = row["nama"]
        kat    = row.get("kategori","")

        card_cls = f"rec-card rec-card-{tk}"
        fill_cls = f"fill-{tk}"
        pill_cls = f"pill pill-{tk}"
        pill_txt = pill_label(tk)

        b_html = lambda v: f'<span class="b1">1</span>' if v else f'<span class="b0">0</span>'

        h_cls = "cv-green" if B else "cv-red"
        j_cls = "cv-green" if J else "cv-red"
        r_cls = "cv-blue"  if R else "cv-red"
        harga_fmt = f"Rp {int(row['harga']):,}"
        jarak_fmt = f"{int(row['jarak'])} m"
        rat_fmt   = f"{row['rating']} ★"

        explain = auto_explain(row, budget, jarak, min_rating)

        # F result
        f_html = f'<span class="b1">1</span> ✓' if F else f'<span class="b0">0</span> ✗'

        return f"""
<div class="{card_cls}">
  <div class="rec-header">
    <div>
      <div class="rec-nama">{nama}</div>
      <span class="rec-kat">{kat}</span>
    </div>
    <div style="text-align:right">
      <div style="font-size:1.15rem;font-weight:700;color:var(--text-color)">{persen}%</div>
      <div style="font-size:0.65rem;opacity:.5;color:var(--text-color)">kecocokan</div>
    </div>
  </div>

  <div class="match-wrap">
    <div class="match-label">
      <span>Tingkat Kecocokan</span>
      <span>Skor: {skor:.3f}</span>
    </div>
    <div class="match-bar-bg">
      <div class="match-bar-fill {fill_cls}" style="width:{min(persen,100)}%"></div>
    </div>
  </div>

  <div class="chip-row">
    <div class="chip">
      <div class="chip-val {h_cls}">{harga_fmt}</div>
      <div class="chip-lbl">Budget (B)</div>
    </div>
    <div class="chip">
      <div class="chip-val {j_cls}">{jarak_fmt}</div>
      <div class="chip-lbl">Jarak (J)</div>
    </div>
    <div class="chip">
      <div class="chip-val {r_cls}">{rat_fmt}</div>
      <div class="chip-lbl">Rating (R)</div>
    </div>
  </div>

  <div class="b-row">
    {b_html(B)} <span class="b-dim">B</span>
    &nbsp;{b_html(J)} <span class="b-dim">J</span>
    &nbsp;{b_html(R)} <span class="b-dim">R</span>
    &nbsp;<span class="b-dim">→ F =</span>&nbsp;{f_html}
  </div>

  <span class="{pill_cls}">{pill_txt}</span>
  <div class="auto-explain">{explain}</div>
</div>"""

    # ── Sangat Direkomendasikan ──────────────────────────────
    df_s = df_work[df_work["tingkat"]=="sangat" ].sort_values("persen", ascending=False)
    df_r = df_work[df_work["tingkat"]=="rekomen"].sort_values("persen", ascending=False)
    df_t = df_work[df_work["tingkat"]=="tidak"  ].sort_values("persen", ascending=False)

    if len(df_s) > 0:
        st.markdown(f'<div class="sec-heading">⭐ Sangat Direkomendasikan &nbsp;<span style="font-weight:400;font-size:.85rem;opacity:.7">({len(df_s)} menu)</span></div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (_, row) in enumerate(df_s.iterrows()):
            with cols[i % 3]:
                st.markdown(render_card(row), unsafe_allow_html=True)

    if len(df_r) > 0:
        st.markdown(f'<div class="sec-heading">✅ Direkomendasikan &nbsp;<span style="font-weight:400;font-size:.85rem;opacity:.7">({len(df_r)} menu)</span></div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (_, row) in enumerate(df_r.iterrows()):
            with cols[i % 3]:
                st.markdown(render_card(row), unsafe_allow_html=True)

    if len(df_t) > 0:
        with st.expander(f"❌ Tidak Direkomendasikan ({len(df_t)} menu) — klik untuk lihat"):
            cols = st.columns(3)
            for i, (_, row) in enumerate(df_t.iterrows()):
                with cols[i % 3]:
                    st.markdown(render_card(row), unsafe_allow_html=True)

    if len(df_s) == 0 and len(df_r) == 0:
        st.warning("⚠️ Tidak ada menu yang memenuhi kriteria. Coba perlonggar budget, jarak, atau rating di sidebar.")


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 2 — BOOLEAN & LOGIKA                                ║
# ╚═══════════════════════════════════════════════════════════╝
with tab2:
    st.markdown('<div class="sec-heading">📌 Konsep Logika Proposisional</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="info-box">
<b>Logika proposisional</b> adalah dasar pengambilan keputusan dalam sistem ini.<br>
Setiap kondisi dinyatakan sebagai proposisi bernilai <b>Benar (1)</b> atau <b>Salah (0)</b>.<br><br>
<b>Aturan keputusan:</b><br>
Jika <i>budget sesuai</i> DAN (<i>jarak dekat</i> ATAU <i>rating bagus</i>)
→ <b>Menu direkomendasikan</b>
</div>
""", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown('<div class="sec-heading">🔣 Model Aljabar Boolean</div>', unsafe_allow_html=True)
        st.markdown("""
<div class="math-box">
<b>Fungsi Keputusan:</b><br><br>
F(B, J, R) = B ∧ (J ∨ R)<br><br>
Keterangan:<br>
B = 1 jika harga ≤ budget kamu<br>
J = 1 jika jarak ≤ batas jarak kamu<br>
R = 1 jika rating ≥ rating minimal kamu<br><br>
F = 1 → Menu DIREKOMENDASIKAN<br>
F = 0 → Menu TIDAK direkomendasikan
</div>
""", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="sec-heading">🔍 Minimisasi K-Map</div>', unsafe_allow_html=True)
        st.markdown("""
<div class="math-box">
Peta Karnaugh (K-Map) menyederhanakan fungsi Boolean:<br><br>
Minterm yang menghasilkan F=1:<br>
m₅ (B=1,J=0,R=1), m₆ (B=1,J=1,R=0), m₇ (B=1,J=1,R=1)<br><br>
Pengelompokan:<br>
{m₅, m₇} → BR &nbsp; | &nbsp; {m₆, m₇} → BJ<br><br>
<b>Hasil: F = BR + BJ = B(J+R)</b> ✔️ Sudah optimal
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="sec-heading">📋 Tabel Kebenaran Lengkap</div>', unsafe_allow_html=True)
    tt = generate_truth_table()
    # render sebagai HTML table
    rows_html = ""
    for _, r in tt.iterrows():
        f_val = int(r["F = B ∧ (J ∨ R)"])
        f_cell = f'<td class="td-yes">1 ✓</td>' if f_val else '<td class="td-no">0 ✗</td>'
        rek = r["Rekomendasi"]
        rows_html += f"""<tr>
          <td>{int(r['B (Budget Sesuai)'])}</td>
          <td>{int(r['J (Jarak Dekat)'])}</td>
          <td>{int(r['R (Rating Baik)'])}</td>
          <td>{int(r['J ∨ R'])}</td>
          {f_cell}
          <td>{rek}</td>
        </tr>"""
    st.markdown(f"""
<table class="styled-table">
  <thead>
    <tr>
      <th>B (Budget)</th><th>J (Jarak)</th><th>R (Rating)</th>
      <th>J ∨ R</th><th>F = B∧(J∨R)</th><th>Keputusan</th>
    </tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>
""", unsafe_allow_html=True)

    st.markdown('<div class="sec-heading">📊 Distribusi Hasil Boolean pada Data</div>', unsafe_allow_html=True)
    ca, cb = st.columns(2)
    with ca:
        pdata = df_work["tingkat"].value_counts().reset_index()
        pdata.columns = ["Tingkat","Jumlah"]
        pdata["Label"] = pdata["Tingkat"].map({
            "sangat":"⭐ Sangat Direk.","rekomen":"✅ Direkomendasikan","tidak":"❌ Tidak"})
        fig_pie = px.pie(pdata, values="Jumlah", names="Label",
                         color_discrete_sequence=["#2ed47a","#5b9cf6","#f76b6b"],
                         title="Distribusi 3 Tingkat Rekomendasi", hole=0.45)
        fig_pie.update_layout(legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_pie, use_container_width=True)
    with cb:
        st.markdown('<div class="info-box">'
                    '<b>Interpretasi Hasil Boolean:</b><br><br>'
                    '⭐ <b>Sangat Direkomendasikan</b> — F=1 dan kecocokan ≥ 70%<br>'
                    '✅ <b>Direkomendasikan</b> — F=1 dan kecocokan 50–69%<br>'
                    '❌ <b>Tidak Direkomendasikan</b> — F=0 (budget tidak sesuai, atau jarak jauh DAN rating rendah)<br><br>'
                    '<b>Contoh:</b><br>'
                    'B=1, J=0, R=1 → F = 1∧(0∨1) = <b>1</b> ✓<br>'
                    'B=0, J=1, R=1 → F = 0∧(1∨1) = <b>0</b> ✗'
                    '</div>', unsafe_allow_html=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 3 — HIMPUNAN                                        ║
# ╚═══════════════════════════════════════════════════════════╝
with tab3:
    st.markdown('<div class="sec-heading">🔵 Konsep Operasi Himpunan</div>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="info-box">
<b>Tiga himpunan didefinisikan dari preferensi pengguna:</b><br><br>
A = {{ menu | harga ≤ Rp {budget:,} }}<br>
B = {{ menu | jarak ≤ {jarak} meter }}<br>
C = {{ menu | rating ≥ {min_rating} }}<br><br>
<b>Operasi:</b> &nbsp; Rekomendasi = A ∩ (B ∪ C)<br><br>
Artinya: budget WAJIB sesuai (∩A), dan minimal jarak dekat ATAU rating bagus (B∪C).
</div>
""", unsafe_allow_html=True)

    info = get_set_info(df_work, budget, jarak, min_rating)
    h1,h2,h3,h4,h5,h6 = st.columns(6)
    h1.metric("Himpunan A", f"{info['A']}")
    h2.metric("Himpunan B", f"{info['B']}")
    h3.metric("Himpunan C", f"{info['C']}")
    h4.metric("B ∪ C",       f"{info['B_union_C']}")
    h5.metric("A ∩ (B∪C)",  f"{info['result']}", delta="hasil akhir")
    h6.metric("Di luar semua", f"{info['outside']}")

    st.markdown('<div class="sec-heading">📋 Anggota Himpunan A ∩ (B ∪ C)</div>', unsafe_allow_html=True)
    final_set = filter_by_sets(df_work, budget, jarak, min_rating)
    if len(final_set) > 0:
        df_show = final_set[["nama","kategori","harga","jarak","rating"]].copy()
        df_show.columns = ["Nama","Kategori","Harga (Rp)","Jarak (m)","Rating"]
        df_show.index = range(1, len(df_show)+1)
        st.dataframe(df_show.style.format({"Harga (Rp)":"{:,.0f}","Jarak (m)":"{:.0f}","Rating":"{:.1f}"}),
                     use_container_width=True)

    st.markdown('<div class="sec-heading">📊 Visualisasi Himpunan</div>', unsafe_allow_html=True)
    va, vb = st.columns(2)
    with va:
        labels = ["A saja","B saja","C saja","A∩B","A∩C","B∩C","A∩B∩C","Di luar"]
        vals   = [
            len(info["A_set"] - info["B_set"] - info["C_set"]),
            len(info["B_set"] - info["A_set"] - info["C_set"]),
            len(info["C_set"] - info["A_set"] - info["B_set"]),
            len(info["A_set"] & info["B_set"] - info["C_set"]),
            len(info["A_set"] & info["C_set"] - info["B_set"]),
            len(info["B_set"] & info["C_set"] - info["A_set"]),
            len(info["A_set"] & info["B_set"] & info["C_set"]),
            info["outside"],
        ]
        fig_bar = px.bar(x=labels, y=vals, title="Ukuran Tiap Bagian Himpunan",
                         color=vals, color_continuous_scale="Blues",
                         labels={"x":"Bagian","y":"Jumlah Menu"})
        fig_bar.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)
    with vb:
        fig_tree = px.treemap(
            names=["Semesta","A (Budget)","B (Jarak)","C (Rating)",
                   "A∩(B∪C)\n(Hasil)","Tidak lolos"],
            parents=["","Semesta","Semesta","Semesta","Semesta","Semesta"],
            values=[len(df_work), info['A'], info['B'], info['C'],
                    info['result'], len(df_work)-info['result']],
            title="Treemap Himpunan"
        )
        st.plotly_chart(fig_tree, use_container_width=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 4 — MATRIKS                                         ║
# ╚═══════════════════════════════════════════════════════════╝
with tab4:
    st.markdown('<div class="sec-heading">🔢 Representasi Data sebagai Matriks</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="info-box">
Seluruh data menu direpresentasikan dalam <b>matriks numerik M ∈ ℝⁿˣ³</b>.<br>
Setiap <b>baris</b> = 1 menu, setiap <b>kolom</b> = 1 kriteria: [harga, jarak, rating].<br><br>
<b>Normalisasi min-max</b> diterapkan agar semua nilai berskala 0–1:<br>
<code>m_ij = (x_ij − min_j) / (max_j − min_j)</code><br><br>
Untuk budget dan jarak: nilai diinvers (1−norm) karena <i>lebih kecil = lebih baik</i>.
</div>
""", unsafe_allow_html=True)

    M_raw, _ = build_matrix(df_work)
    M_n      = normalize_matrix(M_raw)
    n_show   = min(10, len(df_work))

    ma, mb = st.columns(2)
    with ma:
        st.markdown("**Matriks Data Asli** (10 baris pertama)")
        df_mr = pd.DataFrame(M_raw[:n_show], columns=["Harga (Rp)","Jarak (m)","Rating"])
        df_mr.index = [f"m{i+1}" for i in range(n_show)]
        st.dataframe(df_mr.style.format({"Harga (Rp)":"{:,.0f}","Jarak (m)":"{:.0f}","Rating":"{:.1f}"}),
                     use_container_width=True)
    with mb:
        st.markdown("**Matriks Ternormalisasi** (10 baris pertama)")
        df_mn = pd.DataFrame(M_n[:n_show], columns=["Budget Score","Jarak Score","Rating Score"])
        df_mn.index = [f"m{i+1}" for i in range(n_show)]
        st.dataframe(df_mn.style.format("{:.4f}"), use_container_width=True)

    st.markdown('<div class="sec-heading">🌡️ Heatmap Matriks Normalisasi</div>', unsafe_allow_html=True)
    n_heat = min(25, len(df_work))
    fig_heat = px.imshow(
        M_n[:n_heat].T,
        x=df_work["nama"].values[:n_heat],
        y=["Budget Score","Jarak Score","Rating Score"],
        color_continuous_scale="RdYlGn",
        title=f"Heatmap Normalisasi — {n_heat} Menu Pertama",
        aspect="auto", text_auto=".2f"
    )
    fig_heat.update_xaxes(tickangle=45, tickfont_size=10)
    st.plotly_chart(fig_heat, use_container_width=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 5 — SPL & BOBOT                                     ║
# ╚═══════════════════════════════════════════════════════════╝
with tab5:
    st.markdown('<div class="sec-heading">📐 Sistem Persamaan Linear (SPL) untuk Pembobotan</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="info-box">
<b>SPL 3 variabel</b> digunakan untuk menghitung bobot optimal w₁, w₂, w₃ dari ketiga kriteria.<br>
Semakin besar bobot, semakin penting kriteria tersebut dalam menentukan skor rekomendasi.<br><br>
Bobot diselesaikan dengan metode <b>Eliminasi Gauss</b> menggunakan <code>numpy.linalg.solve</code>.
</div>
""", unsafe_allow_html=True)

    sa, sb = st.columns(2)
    with sa:
        st.markdown(f"""
<div class="math-box">
<b>Sistem 3 Persamaan:</b><br><br>
(1) &nbsp;w₁ + w₂ + w₃ = 1 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(normalisasi total)<br>
(2) &nbsp;{w_budget}·w₁ − {w_jarak}·w₂ = 0 &nbsp;&nbsp;&nbsp;&nbsp;(rasio budget : jarak)<br>
(3) &nbsp;{w_rating}·w₂ − {w_jarak}·w₃ = 0 &nbsp;&nbsp;&nbsp;&nbsp;(rasio rating : jarak)<br><br>
Diselesaikan: numpy.linalg.solve(A, b)
</div>
""", unsafe_allow_html=True)

    w_sol, detail = solve_spl(w_budget, w_jarak, w_rating)
    with sb:
        if w_sol is not None:
            st.markdown(f"""
<div class="math-box">
<b>Solusi Bobot Akhir:</b><br><br>
w₁ (Budget)  = {w_sol[0]:.4f} &nbsp; ({w_sol[0]*100:.1f}%)<br>
w₂ (Jarak)   = {w_sol[1]:.4f} &nbsp; ({w_sol[1]*100:.1f}%)<br>
w₃ (Rating)  = {w_sol[2]:.4f} &nbsp; ({w_sol[2]*100:.1f}%)<br><br>
<b>Rumus Skor:</b><br>
Skor = {w_sol[0]:.3f}·B_score + {w_sol[1]:.3f}·J_score + {w_sol[2]:.3f}·R_score
</div>
""", unsafe_allow_html=True)

    if w_sol is not None:
        st.markdown('<div class="sec-heading">📊 Matriks Augmented & Proses Eliminasi Gauss</div>', unsafe_allow_html=True)
        st.code(detail, language="text")

        st.markdown('<div class="sec-heading">📊 Visualisasi Bobot</div>', unsafe_allow_html=True)
        wa, wb = st.columns(2)
        with wa:
            fig_w = px.bar(
                x=["w₁ Budget","w₂ Jarak","w₃ Rating"],
                y=[w_sol[0], w_sol[1], w_sol[2]],
                color=["w₁ Budget","w₂ Jarak","w₃ Rating"],
                color_discrete_sequence=["#2ed47a","#5b9cf6","#E8593C"],
                title="Distribusi Bobot Kriteria (SPL)",
                labels={"x":"Kriteria","y":"Bobot"}
            )
            fig_w.update_layout(showlegend=False)
            st.plotly_chart(fig_w, use_container_width=True)
        with wb:
            # Gauge rata-rata kecocokan
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=avg_persen,
                title={"text": "Rata-rata Kecocokan Menu Lolos (%)"},
                delta={"reference": 70},
                gauge={
                    "axis": {"range": [0,100]},
                    "bar":  {"color": "#2ed47a"},
                    "steps": [
                        {"range":[0,50],   "color":"rgba(247,107,107,0.2)"},
                        {"range":[50,70],  "color":"rgba(91,156,246,0.2)"},
                        {"range":[70,100], "color":"rgba(46,212,122,0.2)"},
                    ],
                    "threshold": {"line":{"color":"#E8593C","width":3},"value":70}
                }
            ))
            fig_gauge.update_layout(height=280)
            st.plotly_chart(fig_gauge, use_container_width=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 6 — VISUALISASI                                     ║
# ╚═══════════════════════════════════════════════════════════╝
with tab6:
    df_vis = df_work.copy()
    df_vis["Status"] = df_vis["tingkat"].map({
        "sangat":"⭐ Sangat Direkomendasikan",
        "rekomen":"✅ Direkomendasikan",
        "tidak":"❌ Tidak Direkomendasikan"
    })
    cmap = {
        "⭐ Sangat Direkomendasikan":"#2ed47a",
        "✅ Direkomendasikan":"#5b9cf6",
        "❌ Tidak Direkomendasikan":"#f76b6b"
    }

    st.markdown('<div class="sec-heading">🏆 Ranking Skor Akhir (Top 15)</div>', unsafe_allow_html=True)
    df_top = df_vis.nlargest(15,"skor_akhir").sort_values("persen")
    df_top["label"] = df_top["persen"].astype(str) + "%"
    fig_rank = px.bar(df_top, x="persen", y="nama", orientation="h",
                      color="Status", color_discrete_map=cmap,
                      text="label",
                      title="Top 15 Menu — Persentase Kecocokan",
                      labels={"persen":"Kecocokan (%)","nama":"Nama Menu"})
    fig_rank.update_traces(textposition="outside")
    fig_rank.update_layout(height=420)
    st.plotly_chart(fig_rank, use_container_width=True)

    va2, vb2 = st.columns(2)
    with va2:
        st.markdown('<div class="sec-heading">💰 Harga vs Rating</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(df_vis, x="harga", y="rating", color="Status",
                            hover_name="nama", size="persen",
                            color_discrete_map=cmap,
                            title="Scatter: Harga vs Rating",
                            labels={"harga":"Harga (Rp)","rating":"Rating"})
        fig_sc.add_vline(x=budget, line_dash="dash", line_color="gray",
                         annotation_text=f"Budget Rp{budget:,}")
        fig_sc.add_hline(y=min_rating, line_dash="dash", line_color="gray",
                         annotation_text=f"Min ★{min_rating}")
        st.plotly_chart(fig_sc, use_container_width=True)

    with vb2:
        st.markdown('<div class="sec-heading">📦 Distribusi Harga per Kategori</div>', unsafe_allow_html=True)
        fig_box = px.box(df_vis, x="kategori", y="harga", color="kategori",
                         title="Sebaran Harga per Kategori",
                         labels={"harga":"Harga (Rp)","kategori":"Kategori"})
        fig_box.update_xaxes(tickangle=30)
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    vc2, vd2 = st.columns(2)
    with vc2:
        st.markdown('<div class="sec-heading">📍 Jarak vs Skor</div>', unsafe_allow_html=True)
        fig_jk = px.scatter(df_vis, x="jarak", y="persen", color="Status",
                            hover_name="nama", color_discrete_map=cmap,
                            title="Jarak vs Kecocokan (%)",
                            labels={"jarak":"Jarak (m)","persen":"Kecocokan (%)"})
        fig_jk.add_vline(x=jarak, line_dash="dash", line_color="gray",
                         annotation_text=f"Batas {jarak}m")
        st.plotly_chart(fig_jk, use_container_width=True)

    with vd2:
        st.markdown('<div class="sec-heading">🍽️ Jumlah Menu per Kategori</div>', unsafe_allow_html=True)
        kat_cnt = df_vis.groupby(["kategori","Status"]).size().reset_index(name="n")
        fig_kat = px.bar(kat_cnt, x="kategori", y="n", color="Status",
                         color_discrete_map=cmap, barmode="stack",
                         title="Distribusi Kategori per Status",
                         labels={"kategori":"Kategori","n":"Jumlah"})
        fig_kat.update_xaxes(tickangle=30)
        st.plotly_chart(fig_kat, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;font-size:0.78rem;opacity:0.4;color:var(--text-color)'>"
    "Sistem Rekomendasi Makanan &nbsp;|&nbsp; Berbasis Konsep Matematika<br>"
    "</div>",
    unsafe_allow_html=True
)
