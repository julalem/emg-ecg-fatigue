"""
MF time course across the three sessions of one participant (fig6).

For each session (I, II, III) the figure shows:
  - top:    filtered EMG signal (20-450 Hz) of the whole recording,
            with the three contractions shaded,
  - bottom: median frequency (MF) of consecutive 1 s windows (50 % overlap)
            inside each contraction, a linear trend per contraction
            and the Delta MF value of that contraction.

Filtering and MF use the same functions as emg_ecg_analysis.py:
  4th-order Butterworth 20-450 Hz (filtfilt), Hann periodogram on 1 s windows,
  MF within 20-450 Hz. Contraction boundaries and Delta MF values are taken
  from the results computed on the manual annotations.

Usage:
  python make_mf_timecourse.py
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

import emg_ecg_analysis as A

matplotlib.rcParams["pdf.fonttype"] = 42

# ── CONFIG ──────────────────────────────────────────────────────
PARTICIPANT = "P2"
RESULTS_CSV = A.RESULTS_DIR / "all_results_manual.csv"     # manual boundaries
OUT_FILE = A.RESULTS_DIR / "figures" / f"fig6_mf_timecourse_{PARTICIPANT}.pdf"
COLOR = "#F28E2B"    # P2 colour used in the other figures
# ────────────────────────────────────────────────────────────────


def session_files(participant):
    """Recordings of one participant, {session number: path}."""
    participant_map = A.load_participant_map()
    files = {}
    for f in sorted(A.RAW_DIR.glob("*SESSION*.txt")):
        p, s = A.parse_recording_name(f, participant_map)
        if p == participant:
            files[s] = f
    return files


def mf_track(seg, t0):
    """MF of consecutive windows of one contraction; returns window
    centre times [s] (in recording time) and MF values [Hz]."""
    t, mf = [], []
    for s in range(0, len(seg) - A.WIN + 1, A.STEP):
        mf.append(A.compute_mf(seg[s:s + A.WIN]))
        t.append(t0 + (s + A.WIN / 2) / A.FS)
    return np.array(t), np.array(mf)


files = session_files(PARTICIPANT)
df = pd.read_csv(RESULTS_CSV)
df = df[df["contestant"] == PARTICIPANT]

fig, axes = plt.subplots(6, 1, figsize=(9, 10.5), sharex=True,
                         gridspec_kw={"height_ratios": [1, 2] * 3})

all_mf = []
for k, sess in enumerate((1, 2, 3)):
    ax_emg, ax_mf = axes[2 * k], axes[2 * k + 1]
    _, emg_raw, _ = A.load_biopac(files[sess])
    emg = A.preprocess_emg(emg_raw)
    t_rec = np.arange(len(emg)) / A.FS

    ax_emg.plot(t_rec, emg, color="#9a9a9a", linewidth=0.3)
    ax_emg.set_ylabel("EMG\n[mV]", fontsize=9)
    ax_emg.set_title(f"Session {['I', 'II', 'III'][k]}", fontsize=10,
                     loc="left", fontweight="bold")

    rows = df[df["measurement"] == sess].sort_values("contraction")
    for _, r in rows.iterrows():
        i0, i1 = int(r.time_start * A.FS), int(r.time_end * A.FS)
        for ax in (ax_emg, ax_mf):
            ax.axvspan(r.time_start, r.time_end, color=COLOR, alpha=0.10,
                       linewidth=0)

        t, mf = mf_track(emg[i0:i1], r.time_start)
        all_mf.append(mf)
        ax_mf.plot(t, mf, "o", color=COLOR, markersize=2.5, alpha=0.6)

        # linear trend of MF within the contraction (visual aid only)
        a, b = np.polyfit(t, mf, 1)
        ax_mf.plot(t, a * t + b, "-", color="#333333", linewidth=1.4)

        # Delta MF label: value from the results table (same as in the thesis);
        # recomputing it here gives almost the same number (boundaries in the
        # CSV are rounded to 0.1 s)
        dmf = r.delta_mf
        ax_mf.text((r.time_start + r.time_end) / 2, 1.0,
                   f"C{int(r.contraction)}: ΔMF = {dmf:+.1f} %",
                   transform=ax_mf.get_xaxis_transform(),
                   ha="center", va="bottom", fontsize=8.5)

    ax_mf.set_ylabel("MF [Hz]", fontsize=9)
    for ax in (ax_emg, ax_mf):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

# same MF scale for all sessions
lo = np.percentile(np.concatenate(all_mf), 0.5) - 3
hi = np.percentile(np.concatenate(all_mf), 99.5) + 6
for k in range(3):
    axes[2 * k + 1].set_ylim(lo, hi)
    axes[2 * k + 1].grid(axis="y", linestyle="--", alpha=0.4)

axes[-1].set_xlabel("Time [s]", fontsize=10)
axes[-1].set_xlim(0, 310)
fig.tight_layout(h_pad=0.6)

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_FILE, bbox_inches="tight")
print("Saved:", OUT_FILE.relative_to(A.ROOT))
