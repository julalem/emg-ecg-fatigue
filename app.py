"""
EMG/ECG Fatigue Analyzer
Interactive Streamlit application for muscle fatigue analysis
(automatic contraction detection + manual verification of the boundaries).
Wrocław University of Science and Technology - Julia Garbera, 2026

The signal processing follows emg_ecg_analysis.py, with one difference:
a too long segment is split at the envelope minimum only if that minimum
falls below T_off.

Usage:
  streamlit run app.py
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import butter, filtfilt, iirnotch, welch, find_peaks

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EMG/ECG Fatigue Analyzer",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── STYLE ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global reset ── */
    .stApp {
        background-color: #f4f6fb !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e8ecf4;
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #3a3f5c !important;
    }

    /* ── Typography ── */
    h1 { color: #1e2248 !important; font-weight: 700 !important; font-size: 1.6rem !important; }
    h2, h3 { color: #1e2248 !important; font-weight: 600 !important; }
    p, span, label { color: #4a5068 !important; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: #ffffff;
        border-radius: 12px;
        padding: 4px 6px;
        gap: 4px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #6b7280 !important;
        font-weight: 600 !important;
        padding: 8px 20px;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: #e5e7eb !important;
        color: #1e2248 !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #f3f4f6 !important;
        color: #1e2248 !important;
    }

    /* ── KPI / metric cards ── */
    .kpi-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 18px 22px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        border-top: 3px solid #9ca3af;
        margin-bottom: 8px;
    }
    .kpi-card.red   { border-top-color: #C44E52; }
    .kpi-card.green { border-top-color: #55A868; }
    .kpi-card.teal  { border-top-color: #4C72B0; }
    .kpi-label { font-size: 11px; color: #9ca3af !important; text-transform: uppercase; letter-spacing: 0.06em; margin: 0 0 4px 0; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #1e2248 !important; margin: 0; line-height: 1.1; }
    .kpi-unit  { font-size: 12px; color: #9ca3af !important; }

    /* ── Section cards ── */
    .section-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 20px 22px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        margin-bottom: 16px;
    }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        color: #1e2248 !important;
        -webkit-text-fill-color: #1e2248 !important;
        background: #f3f4f6 !important;
        border: 1px solid #d1d5db !important;
    }
    .stButton > button[kind="primary"] {
        background: #e5e7eb !important;
        border: 1.5px solid #c4c9d4 !important;
        border-radius: 10px !important;
        color: #1e2248 !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        padding: 12px 24px !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.10) !important;
        text-shadow: none !important;
        -webkit-text-fill-color: #1e2248 !important;
        transition: background 0.15s !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: #d1d5db !important;
        box-shadow: 0 3px 10px rgba(0,0,0,0.13) !important;
    }
    /* force emoji + text color in all child nodes */
    .stButton > button * {
        color: #1e2248 !important;
        -webkit-text-fill-color: #1e2248 !important;
        text-shadow: none !important;
    }
    /* Tab text fix */
    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span {
        color: #1e2248 !important;
        -webkit-text-fill-color: #1e2248 !important;
    }
    .stTabs [aria-selected="false"],
    .stTabs [aria-selected="false"] p,
    .stTabs [aria-selected="false"] span {
        color: #6b7280 !important;
        -webkit-text-fill-color: #6b7280 !important;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border-radius: 14px;
        border: 2px dashed #c7d2fe !important;
        padding: 20px;
    }

    /* ── Metrics (st.metric) ── */
    [data-testid="metric-container"] {
        background: #ffffff;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    [data-testid="metric-container"] label { color: #9ca3af !important; font-size: 11px !important; text-transform: uppercase; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #1e2248 !important; font-weight: 700 !important; }

    /* ── Expanders ── */
    .streamlit-expanderHeader {
        background: #f8f9ff !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        color: #1e2248 !important;
    }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

    /* ── Alerts ── */
    .stAlert { border-radius: 12px !important; }

    /* ── Sidebar items ── */
    .sidebar-logo {
        text-align: center;
        padding: 10px 0 16px 0;
        border-bottom: 1px solid #e8ecf4;
        margin-bottom: 16px;
    }
    .sidebar-section {
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9ca3af !important;
        margin: 16px 0 6px 0;
        font-weight: 600;
    }

    /* ── Plotly chart background ── */
    .js-plotly-plot .plotly { border-radius: 12px; }

    /* ── Divider ── */
    hr { border-color: #e8ecf4 !important; }
</style>
""", unsafe_allow_html=True)

FS = 1000  # Hz

# ─── PLOT THEME ──────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    plot_bgcolor="#ffffff",
    paper_bgcolor="#ffffff",
    font=dict(family="Inter, sans-serif", color="#4a5068", size=12),
    xaxis=dict(gridcolor="#f0f0f5", linecolor="#e8ecf4", zerolinecolor="#e8ecf4"),
    yaxis=dict(gridcolor="#f0f0f5", linecolor="#e8ecf4", zerolinecolor="#e8ecf4"),
)

PALETTE = {
    "P1": "#4C72B0", "P2": "#DD8452", "P3": "#55A868",
    "P4": "#C44E52", "P5": "#8172B3", "P6": "#937860", "P7": "#DA8BC3",
}

# ─── DSP FUNCTIONS ───────────────────────────────────────────────────────────
def bandpass(sig, lo, hi, fs=FS, order=4):
    nyq = fs / 2
    b, a = butter(order, [lo / nyq, hi / nyq], btype='band')
    return filtfilt(b, a, sig)

def notch(sig, freq=50, fs=FS, q=30):
    b, a = iirnotch(freq / (fs / 2), q)
    return filtfilt(b, a, sig)

def preprocess(emg_raw, ecg_raw):
    emg_f = bandpass(emg_raw, 20, 450)
    ecg_f = notch(bandpass(ecg_raw, 0.5, 35))
    return emg_f, ecg_f

def detect_segments(emg_filt, fs=FS, win_ms=100,
                    min_dur=50.0, max_dur=80.0,
                    T_on_factor=0.20, T_off_factor=0.15,
                    min_off_time_s=2.0, max_gap_s=4.0):
    win = int(win_ms / 1000 * fs)
    rms_env = np.array([
        np.sqrt(np.mean(emg_filt[i:i + win] ** 2))
        for i in range(0, len(emg_filt) - win, win)
    ])
    bin_s = win / fs
    smooth_n = max(1, int(round(1.0 / bin_s)))
    smooth = np.convolve(rms_env, np.ones(smooth_n) / smooth_n, mode='same')

    baseline   = np.percentile(smooth, 10)
    peak_level = np.percentile(smooth, 95)
    amplitude  = max(peak_level - baseline, 1e-6)
    T_on  = baseline + amplitude * T_on_factor
    T_off = baseline + amplitude * T_off_factor

    segments, state, start_idx, off_counter = [], "rest", 0, 0
    min_off_bins = max(1, int(round(min_off_time_s / bin_s)))
    for i, val in enumerate(smooth):
        if state == "rest":
            if val > T_on:
                state, start_idx, off_counter = "active", i, 0
        else:
            if val < T_off:
                off_counter += 1
                if off_counter >= min_off_bins:
                    segments.append((start_idx, i - off_counter + 1))
                    state = "rest"
            else:
                off_counter = 0
    if state == "active":
        segments.append((start_idx, len(smooth) - 1))

    gap_bins = int(round(max_gap_s / bin_s))
    merged = []
    for s, e in segments:
        if merged and s - merged[-1][1] <= gap_bins:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append([s, e])

    final = []
    for s, e in merged:
        dur = (e - s) * bin_s
        if dur < min_dur:
            continue
        if dur > max_dur:
            mid_s = s + int((e - s) * 0.3)
            mid_e = s + int((e - s) * 0.7)
            if mid_e > mid_s:
                cut = mid_s + np.argmin(smooth[mid_s:mid_e])
                if smooth[cut] < T_off:
                    final.append((s * win, cut * win))
                    final.append((cut * win, min(e * win, len(emg_filt))))
                    continue
        final.append((s * win, min(e * win, len(emg_filt))))

    return final, (T_on, T_off, baseline), smooth, bin_s

def compute_emg_metrics(seg, fs=FS, win=1000, step=500):
    rms_w, mf_w = [], []
    for start in range(0, len(seg) - win, step):
        chunk = seg[start:start + win]
        rms_w.append(float(np.sqrt(np.mean(chunk ** 2))))
        freqs, psd = welch(chunk, fs=fs, nperseg=min(len(chunk), win))
        mask = (freqs >= 20) & (freqs <= 450)
        fm, pm = freqs[mask], psd[mask]
        if pm.sum() > 0:
            cum = np.cumsum(pm)
            idx = np.searchsorted(cum, cum[-1] / 2)
            mf_w.append(float(fm[min(idx, len(fm) - 1)]))
    mf_w = np.array(mf_w)
    if len(mf_w) < 5:
        return None
    mf_start = float(np.mean(mf_w[:5]))
    mf_end   = float(np.mean(mf_w[-5:]))
    delta_mf = (mf_end - mf_start) / mf_start * 100
    return {
        "rms_mean": round(float(np.mean(rms_w)), 4),
        "mf_start": round(mf_start, 1),
        "mf_end":   round(mf_end, 1),
        "delta_mf": round(delta_mf, 1),
        "mf_w":     mf_w,
    }

def compute_hrv(ecg_seg, fs=FS):
    seg = ecg_seg.copy()
    if abs(seg.min()) > abs(seg.max()):
        seg = -seg
    thr = np.percentile(seg, 80)
    peaks, _ = find_peaks(seg, height=thr,
                          distance=int(0.35 * fs),
                          prominence=np.std(seg) * 0.5)
    if len(peaks) < 3:
        return {"HR": None, "RMSSD": None, "SDNN": None, "n_peaks": len(peaks)}
    rr = np.diff(peaks) / fs * 1000
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 2:
        return {"HR": None, "RMSSD": None, "SDNN": None, "n_peaks": len(peaks)}
    return {
        "HR":     round(60000 / np.mean(rr), 1),
        "RMSSD":  round(float(np.sqrt(np.mean(np.diff(rr) ** 2))), 1),
        "SDNN":   round(float(np.std(rr)), 1),
        "n_peaks": len(peaks),
        "peaks":   peaks,
        "rr":      rr,
    }

# ─── FILE LOADER ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_biopac(file_bytes):
    lines = file_bytes.decode("utf-8", errors="replace").splitlines()
    data = []
    for line in lines[8:]:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        try:
            data.append((float(parts[1].replace(",", ".")),
                         float(parts[2].replace(",", "."))))
        except ValueError:
            continue
    arr = np.array(data)
    if len(arr) == 0:
        return None, None
    return arr[:, 0], arr[:, 1]   # emg, ecg

# ─── SESSION STATE ───────────────────────────────────────────────────────────
N_SESSIONS = 3  # max number of sessions that can be uploaded

def init_state():
    # Single-file state (kept for Tab 2 / Tab 3 single-session view)
    singles = {
        "emg_raw": None, "ecg_raw": None,
        "emg_f": None,   "ecg_f": None,
        "auto_segs": [],
        "user_segs": [],
        "metrics": [],
        "file_name": "",
        "computed": False,
        "active_session": 0,   # index into sessions list
    }
    for k, v in singles.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Multi-session state: list of dicts, one per uploaded session
    if "sessions" not in st.session_state:
        st.session_state["sessions"] = []   # filled on upload

init_state()

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:13px; font-weight:700; color:#1e2248; letter-spacing:0.04em;">
            EMG/ECG Fatigue Analyzer
        </div>
        <div style="font-size:11px; color:#9ca3af; margin-top:4px;">
            Wrocław University of Science and Technology · 2026
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="sidebar-section">Contraction Detection</p>', unsafe_allow_html=True)
    T_on_factor  = st.slider("T_on threshold", 0.05, 0.50, 0.20, 0.01,
                             help="Fraction of amplitude to trigger contraction start")
    T_off_factor = st.slider("T_off threshold", 0.03, 0.40, 0.15, 0.01,
                             help="Fraction of amplitude to trigger contraction end")
    min_dur = st.slider("Min duration [s]", 10.0, 80.0, 50.0, 1.0)  # default 50 s
    max_dur = st.slider("Max duration [s]", 60.0, 120.0, 80.0, 1.0)  # default 80 s
    min_off = st.slider("Min rest [s]", 1.0, 10.0, 2.0, 0.5)

    st.markdown('<p class="sidebar-section">Display</p>', unsafe_allow_html=True)
    show_envelope   = st.checkbox("RMS envelope", value=True)
    show_thresholds = st.checkbox("T_on / T_off lines", value=True)
    show_rpeaks     = st.checkbox("R-peaks on ECG", value=True)

    st.markdown('<p class="sidebar-section">Language</p>', unsafe_allow_html=True)
    lang = st.radio("Language", ["English", "Polski"], label_visibility="collapsed")
    PL = lang == "Polski"

    st.markdown('<p class="sidebar-section">About</p>', unsafe_allow_html=True)
    st.caption("EMG/ECG Fatigue Analyzer v1.0  \nJulia Garbera · PWr 2026  \nBIOPAC MP36")

# ─── HEADER ──────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([6, 1])
with col_title:
    st.markdown("# EMG/ECG Fatigue Analyzer")
    st.caption("Human-in-the-loop muscle fatigue analysis · Upload → Review → Export")

st.markdown("---")

if PL:
    tab_labels = ["Wgraj i wykryj", "Weryfikacja", "Wyniki", "Porównanie sesji", "Dashboard", "Instrukcja"]
else:
    tab_labels = ["Upload & Detect", "Review Contractions", "Results", "Session Comparison", "Dashboard", "Instructions"]

tab_upload, tab_review, tab_results, tab_compare, tab_dashboard, tab_info = st.tabs(tab_labels)

# ═══════════════════════════════════════════════════════════════
# TAB 1 - UPLOAD & DETECT
# ═══════════════════════════════════════════════════════════════
with tab_upload:
    col_upload, col_info = st.columns([3, 2])
    with col_upload:
        st.markdown("### " + ("Wgraj pliki BIOPAC (do 3 sesji)" if PL else "Upload BIOPAC files (up to 3 sessions)"))
        uploaded_files = st.file_uploader(
            "BIOPAC MP36 (.txt) - 3 kolumny: czas, EMG, ECG" if PL else "BIOPAC MP36 (.txt) - 3 columns: time, EMG, ECG",
            type=["txt"],
            accept_multiple_files=True,
            help="Eksport z AcqKnowledge: File → Save As → Text (tab-delimited)" if PL else "Export from AcqKnowledge: File → Save As → Text (tab-delimited)"
        )

    with col_info:
        st.markdown("### " + ("Oczekiwany format" if PL else "Expected format"))
        st.code("8 header lines\ntime[min]  EMG[mV]  ECG[mV]\n0.000000   0.123    0.456\n...", language="text")
        st.caption(("Wgraj 1–3 pliki. Każdy = jedna sesja." if PL else "Upload 1–3 files. Each file = one session."))

    if uploaded_files:
        if len(uploaded_files) > N_SESSIONS:
            st.warning(f"Max {N_SESSIONS} files; only the first {N_SESSIONS} will be used.")
            uploaded_files = uploaded_files[:N_SESSIONS]

        # Reload files only when the set of uploaded files changes
        upload_sig = tuple((uf.name, uf.size) for uf in uploaded_files)
        if st.session_state.get("upload_sig") != upload_sig:
            st.session_state.upload_sig = upload_sig

            sessions_loaded = []
            for i, uf in enumerate(uploaded_files):
                with st.spinner(f"{'Wczytywanie' if PL else 'Loading'} {uf.name}…"):
                    emg_raw, ecg_raw = load_biopac(uf.read())
                if emg_raw is None:
                    st.error(f"{'Nie można przetworzyć' if PL else 'Could not parse'}: {uf.name}")
                    continue
                emg_f, ecg_f = preprocess(emg_raw, ecg_raw)
                sessions_loaded.append({
                    "label": f"Session {i+1}",
                    "file_name": uf.name,
                    "emg_raw": emg_raw, "ecg_raw": ecg_raw,
                    "emg_f": emg_f,     "ecg_f": ecg_f,
                    "user_segs": [],
                    "smooth": None, "bin_s": None, "thresholds": None,
                    "metrics": [],
                    "computed": False,
                })

            if sessions_loaded:
                st.session_state.sessions = sessions_loaded
                s0 = sessions_loaded[0]
                st.session_state.emg_raw   = s0["emg_raw"]
                st.session_state.ecg_raw   = s0["ecg_raw"]
                st.session_state.emg_f     = s0["emg_f"]
                st.session_state.ecg_f     = s0["ecg_f"]
                st.session_state.file_name = s0["file_name"]
                st.session_state.user_segs = []
                st.session_state.computed  = False
                st.session_state.active_session = 0

        for s in st.session_state.sessions:
            dur = len(s["emg_raw"]) / FS
            st.success(f"**{s['label']}**: {s['file_name']} · {dur:.0f} s ({len(s['emg_raw']):,} {'próbek' if PL else 'samples'})")

    # Session selector (shown when >1 session loaded)
    sessions = st.session_state.sessions
    if len(sessions) > 1:
        st.divider()
        st.markdown("#### " + ("Wybierz sesję do weryfikacji:" if PL else "Select session to review:"))
        sel_labels = [s["label"] for s in sessions]
        active_idx = st.radio("", sel_labels, horizontal=True,
                              index=st.session_state.active_session,
                              label_visibility="collapsed")
        st.session_state.active_session = sel_labels.index(active_idx)
        active_s = sessions[st.session_state.active_session]
        # sync single-session pointers
        st.session_state.emg_f     = active_s["emg_f"]
        st.session_state.ecg_f     = active_s["ecg_f"]
        st.session_state.file_name = active_s["file_name"]
        st.session_state.user_segs = active_s["user_segs"]
        st.session_state.computed  = active_s["computed"]
        if active_s["smooth"] is not None:
            st.session_state.smooth     = active_s["smooth"]
            st.session_state.bin_s      = active_s["bin_s"]
            st.session_state.thresholds = active_s["thresholds"]

    if st.session_state.emg_f is not None:
        # show info row
        emg_raw = st.session_state.emg_raw if len(sessions) == 0 else \
                  sessions[st.session_state.active_session]["emg_raw"]
        duration_s = len(emg_raw) / FS
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Czas trwania" if PL else "Duration", f"{duration_s:.0f} s")
        col_b.metric("Częstotliwość próbkowania" if PL else "Sampling rate", "1000 Hz")
        col_c.metric("Kanały" if PL else "Channels", "EMG + ECG")

        st.divider()
        sess_label = sessions[st.session_state.active_session]["label"] if sessions else ""
        btn_label = f"{'Uruchom wykrywanie skurczów' if PL else 'Run contraction detection'}" + (f" ({sess_label})" if sess_label else "")
        if st.button(btn_label, type="primary", use_container_width=True):
            with st.spinner("Wykrywanie skurczów…" if PL else "Detecting contractions…"):
                segs, thresholds, smooth, bin_s = detect_segments(
                    st.session_state.emg_f,
                    T_on_factor=T_on_factor,
                    T_off_factor=T_off_factor,
                    min_dur=min_dur,
                    max_dur=max_dur,
                    min_off_time_s=min_off,
                )
                user_segs = [
                    {"start": s / FS, "end": e / FS, "active": True}
                    for s, e in segs
                ]
                st.session_state.auto_segs = [(s / FS, e / FS) for s, e in segs]
                st.session_state.user_segs = user_segs
                st.session_state.smooth = smooth
                st.session_state.bin_s = bin_s
                st.session_state.thresholds = thresholds
                st.session_state.computed = False
                # write back to sessions list
                if sessions:
                    idx = st.session_state.active_session
                    sessions[idx]["user_segs"]   = user_segs
                    sessions[idx]["smooth"]      = smooth
                    sessions[idx]["bin_s"]       = bin_s
                    sessions[idx]["thresholds"]  = thresholds
                    sessions[idx]["computed"]    = False

            n = len(segs)
            if n == 0:
                st.warning("Nie wykryto skurczów. Spróbuj obniżyć próg T_on." if PL else "No contractions detected. Try lowering T_on threshold.")
            else:
                next_tab = "Weryfikacja" if PL else "Review Contractions"
                st.success(f"Wykryto **{n} skurcz{'e' if 2<=n<=4 else 'ów' if n>=5 else ''}** → przejdź do **{next_tab}**" if PL else
                           f"Detected **{n} contraction{'s' if n != 1 else ''}** → go to **{next_tab}** tab")

# ═══════════════════════════════════════════════════════════════
# TAB 2 - REVIEW
# ═══════════════════════════════════════════════════════════════
with tab_review:
    # Session selector in Review tab (when multiple sessions loaded)
    sessions = st.session_state.get("sessions", [])
    if len(sessions) > 1:
        sel_labels = [s["label"] for s in sessions]
        active_idx = st.radio(
            ("Sesja:" if PL else "Session:"),
            sel_labels, horizontal=True,
            index=st.session_state.active_session,
        )
        new_idx = sel_labels.index(active_idx)
        if new_idx != st.session_state.active_session:
            st.session_state.active_session = new_idx
            active_s = sessions[new_idx]
            st.session_state.emg_f     = active_s["emg_f"]
            st.session_state.ecg_f     = active_s["ecg_f"]
            st.session_state.file_name = active_s["file_name"]
            st.session_state.user_segs = active_s["user_segs"]
            st.session_state.computed  = active_s["computed"]
            st.session_state.metrics   = active_s.get("metrics", [])
            if active_s["smooth"] is not None:
                st.session_state.smooth     = active_s["smooth"]
                st.session_state.bin_s      = active_s["bin_s"]
                st.session_state.thresholds = active_s["thresholds"]
            st.rerun()
        st.divider()

    if not st.session_state.user_segs:
        st.info("Wgraj plik i uruchom wykrywanie (Tab 1)." if PL else "Upload a file and run detection first (Tab 1).")
    else:
        emg_f = st.session_state.emg_f
        ecg_f = st.session_state.ecg_f
        t = np.arange(len(emg_f)) / FS

        st.markdown("### " + ("Oś czasu sygnałów" if PL else "Signal timeline"))
        st.caption("Powiększaj / przesuwaj wykres - niebieski obszar = wykryty skurcz" if PL else
                   "Zoom / pan on either chart - axes stay synchronized · Blue shading = detected contraction")

        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=("EMG (filtered 20–450 Hz)", "ECG (filtered 0.5–35 Hz + notch 50 Hz)"),
        )

        ds = max(1, len(t) // 20000)
        t_ds   = t[::ds]
        emg_ds = emg_f[::ds]
        ecg_ds = ecg_f[::ds]

        fig.add_trace(go.Scatter(x=t_ds, y=emg_ds, mode="lines",
                                 line=dict(color="#4C72B0", width=0.8),
                                 name="EMG", hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t_ds, y=ecg_ds, mode="lines",
                                 line=dict(color="#C44E52", width=0.8),
                                 name="ECG", hoverinfo="skip"), row=2, col=1)

        if show_envelope and "smooth" in st.session_state:
            smooth = st.session_state.smooth
            bin_s  = st.session_state.bin_s
            t_env  = np.arange(len(smooth)) * bin_s
            fig.add_trace(go.Scatter(x=t_env, y=smooth, mode="lines",
                                     line=dict(color="#DD8452", width=2),
                                     name="RMS envelope", opacity=0.9), row=1, col=1)

        if show_thresholds and "thresholds" in st.session_state:
            T_on_v, T_off_v, _ = st.session_state.thresholds
            for val, label, color, pos in [(T_on_v, "T_on", "#55A868", "top left"),
                                           (T_off_v, "T_off", "#8172B3", "bottom left")]:
                fig.add_hline(y=val, line=dict(color=color, width=1, dash="dash"),
                              annotation_text=label, annotation_position=pos,
                              annotation_font=dict(color=color, size=11),
                              row=1, col=1)

        for i, seg in enumerate(st.session_state.user_segs):
            if not seg["active"]:
                continue
            color = "rgba(76,114,176,0.10)"
            for row in [1, 2]:
                fig.add_vrect(x0=seg["start"], x1=seg["end"],
                              fillcolor=color, line_width=0,
                              row=row, col=1)
            mid = (seg["start"] + seg["end"]) / 2
            fig.add_annotation(x=mid, y=0.98, xref="x", yref="y domain",
                                yanchor="top", text=f"#{i+1}", showarrow=False,
                                font=dict(size=11, color="#1e2248"))

        if show_rpeaks:
            hrv_full = compute_hrv(ecg_f)
            if hrv_full.get("peaks") is not None:
                pk = hrv_full["peaks"]
                fig.add_trace(go.Scatter(
                    x=t[pk], y=ecg_f[pk], mode="markers",
                    marker=dict(symbol="x", size=5, color="#1e2248"),
                    name="R-peaks"), row=2, col=1)

        fig.update_layout(
            **PLOT_LAYOUT,
            height=540,
            margin=dict(l=60, r=20, t=50, b=20),
            showlegend=False,
            hovermode="x unified",
        )
        fig.update_xaxes(title_text="Time [s]", row=2, col=1, gridcolor="#f0f0f5")
        fig.update_yaxes(gridcolor="#f0f0f5")

        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})

        st.divider()
        st.markdown("### " + ("Korekta granic skurczów" if PL else "Correct contraction boundaries"))
        st.caption("Dostosuj czas początku/końca lub dezaktywuj fałszywe detekcje." if PL else
                   "Adjust start/end times or disable false positives.")

        total_dur = len(emg_f) / FS

        sid = st.session_state.active_session
        for i, seg in enumerate(st.session_state.user_segs):
            label_active = "· aktywny" if PL else "· active"
            label_disabled = "· wyłączony" if PL else "· disabled"
            with st.expander(
                f"{'Skurcz' if PL else 'Contraction'} #{i+1}  |  "
                f"{seg['start']:.1f} – {seg['end']:.1f} s  "
                f"({seg['end']-seg['start']:.1f} s)  "
                f"{label_active if seg['active'] else label_disabled}",
                expanded=False
            ):
                col1, col2, col3 = st.columns([2, 2, 1])
                new_start = col1.number_input(
                    "Start [s]", min_value=0.0, max_value=float(total_dur),
                    value=float(seg["start"]), step=0.1,
                    key=f"start_{sid}_{i}"
                )
                new_end = col2.number_input(
                    "End [s]", min_value=0.0, max_value=float(total_dur),
                    value=float(seg["end"]), step=0.1,
                    key=f"end_{sid}_{i}"
                )
                new_active = col3.checkbox("Aktywny" if PL else "Active", value=seg["active"], key=f"active_{sid}_{i}")

                if (new_start != seg["start"] or new_end != seg["end"] or
                        new_active != seg["active"]):
                    st.session_state.user_segs[i] = {
                        "start": new_start, "end": new_end, "active": new_active
                    }

                s_idx = int(new_start * FS)
                e_idx = int(new_end * FS)
                seg_emg = emg_f[s_idx:e_idx]
                seg_ecg = ecg_f[s_idx:e_idx]
                t_seg   = np.arange(len(seg_emg)) / FS + new_start

                fig_mini = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                         vertical_spacing=0.05,
                                         subplot_titles=("EMG", "ECG"))
                ds2 = max(1, len(t_seg) // 5000)
                fig_mini.add_trace(go.Scatter(x=t_seg[::ds2], y=seg_emg[::ds2],
                                              line=dict(color="#4C72B0", width=1),
                                              showlegend=False), row=1, col=1)
                fig_mini.add_trace(go.Scatter(x=t_seg[::ds2], y=seg_ecg[::ds2],
                                              line=dict(color="#C44E52", width=1),
                                              showlegend=False), row=2, col=1)
                fig_mini.update_layout(
                    height=250,
                    margin=dict(l=40, r=10, t=30, b=20),
                    plot_bgcolor="#ffffff",
                    paper_bgcolor="#ffffff",
                )
                st.plotly_chart(fig_mini, use_container_width=True,
                                config={"displayModeBar": False})

        st.divider()
        add_label = "Dodaj skurcz ręcznie" if PL else "Add custom contraction"
        with st.expander(add_label):
            st.caption("Użyj tej opcji jeśli algorytm pominął skurcz widoczny na wykresie." if PL else
                       "Use this if the algorithm missed a contraction visible on the chart.")
            col_a, col_b = st.columns(2)
            new_s = col_a.number_input("Start [s]", 0.0, float(total_dur), 0.0, 0.1, key="new_s")
            new_e = col_b.number_input("End [s]",   0.0, float(total_dur), 60.0, 0.1, key="new_e")
            if st.button("Dodaj skurcz" if PL else "Add contraction"):
                st.session_state.user_segs.append(
                    {"start": new_s, "end": new_e, "active": True}
                )
                st.session_state.computed = False
                st.rerun()

        st.divider()
        btn_compute = "Oblicz metryki dla aktywnych skurczów" if PL else "Compute metrics for all active contractions"
        if st.button(btn_compute, type="primary", use_container_width=True):
            st.session_state.computed = False
            with st.spinner("Obliczanie ΔMF + HRV…" if PL else "Computing ΔMF + HRV…"):
                metrics = []
                for i, seg in enumerate(st.session_state.user_segs):
                    if not seg["active"]:
                        continue
                    s_idx = int(seg["start"] * FS)
                    e_idx = int(seg["end"] * FS)
                    emg_seg = emg_f[s_idx:e_idx]
                    ecg_seg = ecg_f[s_idx:e_idx]
                    emg_m = compute_emg_metrics(emg_seg)
                    hrv_m = compute_hrv(ecg_seg)
                    if emg_m is None:
                        continue
                    metrics.append({
                        "contraction": i + 1,
                        "time_start":  round(seg["start"], 1),
                        "time_end":    round(seg["end"], 1),
                        "duration":    round(seg["end"] - seg["start"], 1),
                        "rms_mean":    emg_m["rms_mean"],
                        "mf_start":    emg_m["mf_start"],
                        "mf_end":      emg_m["mf_end"],
                        "delta_mf":    emg_m["delta_mf"],
                        "HR":          hrv_m.get("HR"),
                        "RMSSD":       hrv_m.get("RMSSD"),
                        "SDNN":        hrv_m.get("SDNN"),
                        "n_R_peaks":   hrv_m.get("n_peaks"),
                    })
                st.session_state.metrics = metrics
                st.session_state.computed = True
                # write back to sessions list so Session Comparison tab can see it
                sessions = st.session_state.get("sessions", [])
                if sessions:
                    idx = st.session_state.active_session
                    sessions[idx]["metrics"]  = metrics
                    sessions[idx]["computed"] = True
            next_tab = "Wyniki" if PL else "Results"
            st.success(f"Obliczono metryki dla {len(metrics)} skurczów → przejdź do **{next_tab}**" if PL else
                       f"Computed metrics for {len(metrics)} contractions → see **{next_tab}** tab")

# ═══════════════════════════════════════════════════════════════
# TAB 3 - RESULTS
# ═══════════════════════════════════════════════════════════════
with tab_results:
    if not st.session_state.computed or not st.session_state.metrics:
        st.info("Compute metrics first (Tab 2 → 'Compute metrics' button).")
    else:
        metrics = st.session_state.metrics
        df = pd.DataFrame(metrics)

        st.markdown(f"### Results - {st.session_state.file_name}")
        st.caption(f"{len(df)} active contractions · all boundaries verified")

        # ── KPI ROW ──────────────────────────────────────────
        mean_dmf   = df["delta_mf"].mean()
        mean_hr    = df["HR"].dropna().mean()
        mean_rmssd = df["RMSSD"].dropna().mean()
        fatigue_n  = (df["delta_mf"] < 0).sum()

        col1, col2, col3, col4 = st.columns(4)
        card_class = "red" if mean_dmf < -5 else "green"
        col1.markdown(f"""<div class="kpi-card {card_class}">
            <p class="kpi-label">Mean ΔMF</p>
            <p class="kpi-value">{mean_dmf:+.1f}<span class="kpi-unit"> %</span></p>
        </div>""", unsafe_allow_html=True)
        col2.markdown(f"""<div class="kpi-card">
            <p class="kpi-label">Mean HR</p>
            <p class="kpi-value">{mean_hr:.0f}<span class="kpi-unit"> bpm</span></p>
        </div>""", unsafe_allow_html=True)
        col3.markdown(f"""<div class="kpi-card teal">
            <p class="kpi-label">Mean RMSSD</p>
            <p class="kpi-value">{mean_rmssd:.1f}<span class="kpi-unit"> ms</span></p>
        </div>""", unsafe_allow_html=True)
        col4.markdown(f"""<div class="kpi-card">
            <p class="kpi-label">Contractions with ΔMF &lt; 0</p>
            <p class="kpi-value">{fatigue_n}<span class="kpi-unit"> / {len(df)}</span></p>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── CHARTS ───────────────────────────────────────────
        col_chart, col_table = st.columns([3, 2])
        with col_chart:
            st.markdown("**ΔMF across contractions**")
            colors = ["#C44E52" if v < 0 else "#55A868" for v in df["delta_mf"]]
            fig_dmf = go.Figure()
            fig_dmf.add_trace(go.Bar(
                x=[f"#{r}" for r in df["contraction"]],
                y=df["delta_mf"],
                marker_color=colors,
                marker_line_width=0,
                text=[f"{v:+.1f}%" for v in df["delta_mf"]],
                textposition="outside",
            ))
            fig_dmf.add_hline(y=0, line_dash="solid", line_color="#d1d5db", line_width=1)
            fig_dmf.update_layout(
                **PLOT_LAYOUT,
                height=300,
                yaxis_title="ΔMF [%]",
                xaxis_title="Contraction",
            )
            fig_dmf.update_xaxes(type="category")
            st.plotly_chart(fig_dmf, use_container_width=True,
                            config={"displayModeBar": False})

            st.markdown("**Median Frequency: start vs end of each contraction**")
            fig_mf = go.Figure()
            fig_mf.add_trace(go.Scatter(
                x=[f"#{r}" for r in df["contraction"]],
                y=df["mf_start"], mode="lines+markers",
                name="MF start", line=dict(color="#4C72B0", width=2),
                marker=dict(size=8),
            ))
            fig_mf.add_trace(go.Scatter(
                x=[f"#{r}" for r in df["contraction"]],
                y=df["mf_end"], mode="lines+markers",
                name="MF end", line=dict(color="#C44E52", width=2, dash="dot"),
                marker=dict(size=8),
            ))
            fig_mf.update_layout(
                **PLOT_LAYOUT,
                height=260,
                yaxis_title="Median Frequency [Hz]",
                xaxis_title="Contraction",
                legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(255,255,255,0.8)"),
                margin=dict(l=60, r=20, t=50, b=40),
            )
            fig_mf.update_xaxes(type="category")
            st.plotly_chart(fig_mf, use_container_width=True,
                            config={"displayModeBar": False})

        with col_table:
            st.markdown("**Detailed metrics table**")
            display_df = df[["contraction", "time_start", "time_end", "duration",
                             "delta_mf", "HR", "RMSSD", "SDNN"]].copy()
            display_df.columns = ["#", "Start [s]", "End [s]", "Dur [s]",
                                   "ΔMF [%]", "HR [bpm]", "RMSSD [ms]", "SDNN [ms]"]

            def color_dmf(val):
                try:
                    v = float(val)
                    if v < -10: return "color: #C44E52; font-weight:bold"
                    if v < 0:   return "color: #DD8452"
                    return "color: #55A868"
                except: return ""

            styled = (display_df.style.map(color_dmf, subset=["ΔMF [%]"])
                      .format(precision=1))
            st.dataframe(styled, use_container_width=True, hide_index=True)

            if df["RMSSD"].notna().any():
                st.markdown("**HR & RMSSD per contraction**")
                fig_hrv = make_subplots(specs=[[{"secondary_y": True}]])
                fig_hrv.add_trace(go.Bar(
                    x=[f"#{r}" for r in df["contraction"]],
                    y=df["HR"], name="HR [bpm]",
                    marker_color="#c9d3e6", marker_line_width=0, opacity=0.9,
                ), secondary_y=False)
                fig_hrv.add_trace(go.Scatter(
                    x=[f"#{r}" for r in df["contraction"]],
                    y=df["RMSSD"], name="RMSSD [ms]",
                    line=dict(color="#4C72B0", width=2),
                    mode="lines+markers", marker=dict(size=7),
                ), secondary_y=True)
                fig_hrv.update_layout(
                    **PLOT_LAYOUT,
                    height=260,
                    margin=dict(l=40, r=50, t=50, b=40),
                    legend=dict(x=0, y=1.2, orientation="h", bgcolor="rgba(255,255,255,0.8)"),
                )
                fig_hrv.update_xaxes(type="category", title_text="Contraction")
                fig_hrv.update_yaxes(title_text="HR [bpm]", secondary_y=False, gridcolor="#f0f0f5")
                fig_hrv.update_yaxes(title_text="RMSSD [ms]", secondary_y=True)
                st.plotly_chart(fig_hrv, use_container_width=True,
                                config={"displayModeBar": False})

        # ── EXPORT ───────────────────────────────────────────
        st.divider()
        col_exp1, col_exp2 = st.columns(2)

        csv_bytes = df.to_csv(index=False, sep=";").encode("utf-8-sig")
        col_exp1.download_button(
            "Download results CSV",
            csv_bytes,
            file_name=f"results_{st.session_state.file_name.replace('.txt','')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        bounds_rows = [["contraction", "start_s", "end_s", "active"]]
        for idx, seg in enumerate(st.session_state.user_segs):
            bounds_rows.append([idx + 1, seg["start"], seg["end"], seg["active"]])
        bounds_df = pd.DataFrame(bounds_rows[1:], columns=bounds_rows[0])
        bounds_bytes = bounds_df.to_csv(index=False, sep=";").encode("utf-8-sig")
        col_exp2.download_button(
            "Download verified boundaries",
            bounds_bytes,
            file_name=f"boundaries_{st.session_state.file_name.replace('.txt','')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ═══════════════════════════════════════════════════════════════
# TAB 4 - SESSION COMPARISON
# ═══════════════════════════════════════════════════════════════
with tab_compare:
    sessions = st.session_state.get("sessions", [])
    # collect only sessions that have computed metrics
    computed_sessions = [s for s in sessions if s.get("computed") and s.get("metrics")]

    if len(computed_sessions) < 2:
        if not sessions:
            st.info(("Wgraj co najmniej 2 pliki w Tab 1, wykryj skurcze i oblicz metryki." if PL else
                              "Upload at least 2 files in Tab 1, detect contractions and compute metrics."))
        else:
            ready = sum(1 for s in sessions if s.get("computed"))
            st.info(("Obliczone metryki" if PL else "Computed metrics") +
                    f": **{ready}/{len(sessions)}** " +
                    ("sesji. Uruchom 'Oblicz metryki' dla każdej sesji." if PL else
                     "sessions. Run 'Compute metrics' for each session."))
    else:
        st.markdown("### " + ("Porównanie sesji" if PL else "Session Comparison"))
        labels = [s["label"] + f" ({s['file_name']})" for s in computed_sessions]

        COMP_COLORS = ["#4C72B0", "#DD8452", "#55A868"]

        # --- ΔMF trend across contractions ---
        st.markdown("#### " + ("Trend ΔMF w kolejnych skurczach" if PL else "ΔMF Trend Across Contractions"))
        fig_dmf = go.Figure()
        for ci, s in enumerate(computed_sessions):
            df_s = pd.DataFrame(s["metrics"])
            if "delta_mf" not in df_s.columns:
                continue
            df_s = df_s.reset_index(drop=True)
            df_s["contraction_no"] = range(1, len(df_s) + 1)
            fig_dmf.add_trace(go.Scatter(
                x=df_s["contraction_no"],
                y=df_s["delta_mf"],
                mode="lines+markers",
                name=s["label"],
                line=dict(color=COMP_COLORS[ci % len(COMP_COLORS)], width=2),
                marker=dict(size=8),
            ))
        fig_dmf.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)
        fig_dmf.update_layout(
            **PLOT_LAYOUT,
            xaxis_title="Contraction #",
            yaxis_title="ΔMF [%]",
            legend_title="Session",
            height=380,
            margin=dict(t=20, b=40),
            hovermode="x unified",
        )
        fig_dmf.update_xaxes(dtick=1)
        st.plotly_chart(fig_dmf, use_container_width=True)

        # --- HR & RMSSD per contraction ---
        st.markdown("#### " + ("HR i RMSSD w kolejnych skurczach" if PL else "HR & RMSSD per Contraction"))
        fig_hr = make_subplots(rows=1, cols=2,
                               subplot_titles=["Heart Rate [bpm]", "RMSSD [ms]"])
        for ci, s in enumerate(computed_sessions):
            df_s = pd.DataFrame(s["metrics"])
            df_s["contraction_no"] = range(1, len(df_s) + 1)
            color = COMP_COLORS[ci % len(COMP_COLORS)]
            if "HR" in df_s.columns:
                fig_hr.add_trace(go.Scatter(
                    x=df_s["contraction_no"], y=df_s["HR"],
                    mode="lines+markers", name=s["label"],
                    line=dict(color=color, width=2), marker=dict(size=7),
                    showlegend=True,
                ), row=1, col=1)
            if "RMSSD" in df_s.columns:
                fig_hr.add_trace(go.Scatter(
                    x=df_s["contraction_no"], y=df_s["RMSSD"],
                    mode="lines+markers", name=s["label"],
                    line=dict(color=color, width=2, dash="dot"), marker=dict(size=7),
                    showlegend=False,
                ), row=1, col=2)
        fig_hr.update_xaxes(title_text="Contraction #", dtick=1,
                            gridcolor="#f0f0f5", linecolor="#e8ecf4")
        fig_hr.update_yaxes(gridcolor="#f0f0f5", linecolor="#e8ecf4")
        fig_hr.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                             font=PLOT_LAYOUT["font"],
                             height=360, margin=dict(t=40, b=40),
                             legend_title="Session", hovermode="x unified")
        st.plotly_chart(fig_hr, use_container_width=True)

        # --- Summary table ---
        st.markdown("#### " + ("Podsumowanie statystyk" if PL else "Summary Statistics"))
        summary_rows = []
        for s in computed_sessions:
            df_s = pd.DataFrame(s["metrics"])
            row = {"Session": s["label"], "File": s["file_name"],
                   "Contractions": len(df_s)}
            names = {"delta_mf": "Mean ΔMF [%]", "HR": "Mean HR [bpm]",
                     "RMSSD": "Mean RMSSD [ms]", "mf_start": "Mean MF start [Hz]",
                     "mf_end": "Mean MF end [Hz]"}
            for col, name in names.items():
                if col in df_s.columns:
                    row[name] = round(df_s[col].mean(), 1)
            summary_rows.append(row)
        st.dataframe(pd.DataFrame(summary_rows).style.format(precision=1),
                     use_container_width=True, hide_index=True)

        # --- export combined CSV ---
        combined_dfs = []
        for s in computed_sessions:
            df_s = pd.DataFrame(s["metrics"]).copy()
            df_s.insert(0, "session", s["label"])
            df_s.insert(1, "file", s["file_name"])
            combined_dfs.append(df_s)
        combined_df = pd.concat(combined_dfs, ignore_index=True)
        st.download_button(
            ("Pobierz CSV wszystkich sesji" if PL else "Download combined sessions CSV"),
            combined_df.to_csv(index=False, sep=";").encode("utf-8-sig"),
            file_name="all_sessions_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ═══════════════════════════════════════════════════════════════
# TAB 5 - DASHBOARD (multi-participant)
# ═══════════════════════════════════════════════════════════════
with tab_dashboard:
    st.markdown("### Multi-participant Dashboard")
    st.caption("Upload a combined results CSV (same format as exported from Results tab)")

    dash_file = st.file_uploader("Upload all_results.csv", type=["csv"],
                                  key="dash_upload")
    if dash_file:
        df_all = pd.read_csv(dash_file)

        # Expect 'participant' column (P1–P7) directly.
        # Also accept 'contestant' as an alias for backward compatibility.
        if "contestant" in df_all.columns and "participant" not in df_all.columns:
            df_all["participant"] = df_all["contestant"]
        elif "participant" not in df_all.columns:
            st.error("CSV must have a 'participant' column (values: P1–P7)")
            st.stop()

        participants = sorted(df_all["participant"].unique())
        sel_p = st.multiselect("Filter participants", participants, default=participants)
        df_f = df_all[df_all["participant"].isin(sel_p)]

        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("**Mean ΔMF per participant**")
            agg = df_f.groupby("participant")["delta_mf"].agg(["mean", "std"]).reindex(sel_p)
            fig1 = go.Figure()
            fig1.add_trace(go.Bar(
                x=agg.index,
                y=agg["mean"],
                error_y=dict(type="data", array=agg["std"], visible=True, color="#9ca3af"),
                marker_color=[PALETTE.get(p, "#aaa") for p in agg.index],
                marker_line_width=0,
                text=[f"{v:+.1f}%" for v in agg["mean"]],
                textposition="outside",
            ))
            fig1.add_hline(y=0, line_dash="solid", line_color="#d1d5db", line_width=1)
            fig1.update_layout(**PLOT_LAYOUT, height=300, yaxis_title="Mean ΔMF [%]")
            st.plotly_chart(fig1, use_container_width=True,
                            config={"displayModeBar": False})

            st.markdown("**Mean RMSSD per participant**")
            agg_hrv = df_f.groupby("participant")["RMSSD"].mean().reindex(sel_p)
            fig3 = go.Figure(go.Bar(
                x=agg_hrv.index, y=agg_hrv.values,
                marker_color=[PALETTE.get(p, "#aaa") for p in agg_hrv.index],
                marker_line_width=0,
                text=[f"{v:.0f}" for v in agg_hrv.values],
                textposition="outside",
            ))
            fig3.update_layout(**PLOT_LAYOUT, height=260, yaxis_title="RMSSD [ms]")
            st.plotly_chart(fig3, use_container_width=True,
                            config={"displayModeBar": False})

        with col_r:
            st.markdown("**ΔMF trend across contractions (Session 1)**")
            if "measurement" in df_f.columns:
                session_no = pd.to_numeric(df_f["measurement"].astype(str).str.extract(r"(\d+)")[0])
                df_s1 = df_f[session_no == 1]
                fig2 = go.Figure()
                for p in sel_p:
                    sub = df_s1[df_s1["participant"] == p].sort_values("contraction")
                    if sub.empty: continue
                    fig2.add_trace(go.Scatter(
                        x=sub["contraction"], y=sub["delta_mf"],
                        mode="lines+markers", name=p,
                        line=dict(color=PALETTE.get(p, "#aaa"), width=2),
                        marker=dict(size=8),
                    ))
                fig2.add_hline(y=0, line_dash="solid", line_color="#d1d5db", line_width=1)
                fig2.update_layout(
                    **PLOT_LAYOUT,
                    height=280,
                    yaxis_title="ΔMF [%]", xaxis_title="Contraction #",
                    legend=dict(x=0.75, y=1, bgcolor="rgba(255,255,255,0.8)"),
                )
                st.plotly_chart(fig2, use_container_width=True,
                                config={"displayModeBar": False})

            st.markdown("**ΔMF vs RMSSD (fatigue–HRV relationship)**")
            agg2 = df_f.groupby("participant")[["delta_mf", "RMSSD"]].mean().reindex(sel_p)
            fig4 = go.Figure()
            for p in sel_p:
                if p not in agg2.index: continue
                row = agg2.loc[p]
                fig4.add_trace(go.Scatter(
                    x=[row["delta_mf"]], y=[row["RMSSD"]],
                    mode="markers+text",
                    text=[p], textposition="top right",
                    marker=dict(size=14, color=PALETTE.get(p, "#aaa"),
                                line=dict(width=1, color="white")),
                    name=p, showlegend=False,
                ))
            if len(agg2.dropna()) >= 2:
                x_vals = agg2["delta_mf"].dropna().values
                y_vals = agg2["RMSSD"].dropna().values
                m, b = np.polyfit(x_vals, y_vals, 1)
                x_line = np.linspace(x_vals.min() - 1, x_vals.max() + 1, 100)
                fig4.add_trace(go.Scatter(
                    x=x_line, y=m * x_line + b,
                    mode="lines", line=dict(color="#c7d2fe", dash="dash", width=1.5),
                    name=f"fit (slope={m:.1f})", showlegend=True,
                ))
            fig4.add_vline(x=0, line_dash="dash", line_color="#e5e7eb")
            fig4.update_layout(
                **PLOT_LAYOUT,
                height=280,
                xaxis_title="Mean ΔMF [%]", yaxis_title="Mean RMSSD [ms]",
                legend=dict(x=0.5, y=-0.2, orientation="h", bgcolor="rgba(255,255,255,0.8)"),
            )
            st.plotly_chart(fig4, use_container_width=True,
                            config={"displayModeBar": False})

# ═══════════════════════════════════════════════════════════════
# TAB 6 - INSTRUCTIONS
# ═══════════════════════════════════════════════════════════════
with tab_info:
    if PL:
        st.markdown("## Jak korzystać z aplikacji")
        st.markdown("""
<div class="section-card">
<h3>O narzędziu</h3>
<p>Aplikacja służy do analizy zmęczenia mięśniowego na podstawie sygnałów <strong>EMG</strong> (elektromiografia) i <strong>ECG</strong> (elektrokardiografia) zarejestrowanych urządzeniem <strong>BIOPAC MP36</strong>.</p>
<p>Łączy automatyczne wykrywanie skurczów z manualną weryfikacją - tzw. <em>human-in-the-loop</em> - co pozwala poprawić błędy automatycznej detekcji przed obliczeniem cech.</p>
</div>
""", unsafe_allow_html=True)

        st.markdown("### Krok po kroku")
        steps = [
            ("1. Wgraj plik", "Wgraj i wykryj",
             "Wgraj plik .txt z BIOPAC MP36. Plik powinien mieć 8 linii nagłówka, następnie kolumny: czas, EMG, ECG (rozdzielone tabulatorem). Aplikacja automatycznie filtruje sygnały: EMG → pasmowo 20–450 Hz, ECG → pasmowo 0,5–35 Hz + filtr wycięcia 50 Hz."),
            ("2. Ustaw parametry", "Pasek boczny",
             "W lewym pasku ustaw progi detekcji T_on i T_off (procent amplitudy sygnału), minimalny i maksymalny czas skurczu oraz minimalną przerwę między skurczami. Następnie kliknij Uruchom wykrywanie skurczów."),
            ("3. Zweryfikuj skurcze", "Weryfikacja",
             "Sprawdź wykryte skurcze na wykresie. Każdy skurcz jest zaznaczony niebieskim obszarem z numerem. W sekcji poniżej możesz korygować czas początku i końca każdego skurczu oraz dezaktywować fałszywe detekcje. Każdy skurcz ma podgląd miniwykresu EMG i ECG."),
            ("4. Oblicz metryki", "Przycisk na dole",
             "Po weryfikacji kliknij Oblicz metryki. Aplikacja oblicza: ΔMF (zmiana częstotliwości mediany EMG - wskaźnik zmęczenia), RMS (amplituda sygnału EMG), HR (tętno), RMSSD i SDNN (parametry zmienności rytmu serca)."),
            ("5. Analizuj wyniki", "Wyniki",
             "Wyniki widoczne są w tabeli i na wykresach. ΔMF < 0 może wskazywać na zmęczenie; wynik pojedynczego skurczu należy interpretować ostrożnie. Eksportuj dane jako CSV przyciskami na dole strony."),
            ("6. Dashboard", "Dashboard",
             "Wgraj zbiorczy plik CSV z wynikami wielu uczestników (format: participant, measurement, contraction, delta_mf, RMSSD…). Dashboard porównuje uczestników i wizualizuje trendy zmęczenia."),
        ]
        for title, location, desc in steps:
            with st.expander(f"{title} - _{location}_"):
                st.write(desc)

        st.markdown("### Metryki - definicje")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
**ΔMF (Delta Median Frequency)**
Zmiana częstotliwości mediany sygnału EMG między początkiem a końcem skurczu:
`ΔMF = (MF_end − MF_start) / MF_start × 100%`
Wartość ujemna może wskazywać na zmęczenie.

**RMS (Root Mean Square)**
Miara amplitudy sygnału EMG - odzwierciedla poziom aktywacji mięśnia.
""")
        with col2:
            st.markdown("""
**HR (Heart Rate)**
Tętno obliczone z interwałów RR w sygnale ECG.

**RMSSD**
Pierwiastek ze średniej kwadratu różnic kolejnych interwałów RR.
Wskaźnik aktywności przywspółczulnego układu nerwowego (relaksacja).

**SDNN**
Odchylenie standardowe interwałów RR - ogólna miara zmienności rytmu serca.
""")

    else:
        st.markdown("## How to use this tool")
        st.markdown("""
<div class="section-card">
<h3>About</h3>
<p>This app analyzes muscle fatigue from <strong>EMG</strong> (electromyography) and <strong>ECG</strong> (electrocardiography) signals recorded with <strong>BIOPAC MP36</strong>.</p>
<p>It combines automatic contraction detection with manual verification - a <em>human-in-the-loop</em> approach - so that detection errors can be corrected before the features are computed.</p>
</div>
""", unsafe_allow_html=True)

        st.markdown("### Step by step")
        steps = [
            ("1. Upload file", "Upload & Detect tab",
             "Upload a .txt file from BIOPAC MP36. The file must have 8 header lines, then columns: time, EMG, ECG (tab-separated). The app automatically filters signals: EMG → bandpass 20–450 Hz, ECG → bandpass 0.5–35 Hz + 50 Hz notch filter."),
            ("2. Set parameters", "Sidebar",
             "In the left sidebar, set detection thresholds T_on and T_off (fraction of signal amplitude), minimum and maximum contraction duration, and minimum rest between contractions. Then click Run contraction detection."),
            ("3. Verify contractions", "Review Contractions tab",
             "Check the detected contractions on the timeline chart. Each contraction is highlighted in blue with a number. Below, you can correct the start/end time of each contraction and disable false detections. Each contraction has a mini EMG+ECG preview."),
            ("4. Compute metrics", "Button at the bottom",
             "After verification, click Compute metrics. The app calculates: ΔMF (median frequency change - fatigue index), RMS (EMG amplitude), HR (heart rate), RMSSD and SDNN (heart rate variability)."),
            ("5. Analyze results", "Results tab",
             "Results are shown in a table and charts. ΔMF < 0 may indicate fatigue; a single contraction should be interpreted with caution. Export data as CSV using the buttons at the bottom."),
            ("6. Dashboard", "Dashboard tab",
             "Upload a combined CSV with results from multiple participants (columns: participant, measurement, contraction, delta_mf, RMSSD…). The dashboard compares participants and visualizes fatigue trends."),
        ]
        for title, location, desc in steps:
            with st.expander(f"{title} - _{location}_"):
                st.write(desc)

        st.markdown("### Metrics - definitions")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
**ΔMF (Delta Median Frequency)**
Change in median frequency of the EMG signal from start to end of contraction:
`ΔMF = (MF_end − MF_start) / MF_start × 100%`
A negative value may indicate fatigue.

**RMS (Root Mean Square)**
Measure of EMG signal amplitude - reflects level of muscle activation.
""")
        with col2:
            st.markdown("""
**HR (Heart Rate)**
Heart rate computed from RR intervals in the ECG signal.

**RMSSD**
Root mean square of successive RR interval differences.
Indicator of parasympathetic nervous system activity (recovery/relaxation).

**SDNN**
Standard deviation of RR intervals - overall measure of heart rate variability.
""")