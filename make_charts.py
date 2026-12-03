"""
Figures for engineering thesis - Julia Garbera
Development of a procedure for identifying the level of fatigue and
physiological activity based on ECG and EMG signals

All figures are saved as vector PDF files without titles
(titles are given in the LaTeX captions).

Input:  results/all_results_manual.csv
Output: results/figures/fig1-fig5 (PDF), results/per_session_summary.csv

Usage:
  python make_charts.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib import rcParams
from pathlib import Path

# ── Global style ────────────────────────────────────────────────
rcParams['font.family']       = 'DejaVu Sans'
rcParams['axes.spines.top']   = False
rcParams['axes.spines.right'] = False
rcParams['axes.grid']         = True
rcParams['grid.alpha']        = 0.35
rcParams['grid.linestyle']    = '--'
rcParams['axes.labelpad']     = 8
rcParams['pdf.fonttype']      = 42      # embed fonts as TrueType

PALETTE = {
    'P1': '#4E79A7', 'P2': '#F28E2B', 'P3': '#E15759', 'P4': '#76B7B2',
    'P5': '#59A14F', 'P6': '#EDC948', 'P7': '#B07AA1',
}
SESSION_MARKERS = {1: 'o', 2: 's', 3: '^'}

ROOT = Path(__file__).resolve().parent
out = ROOT / "results" / "figures"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "results" / "all_results_manual.csv")
df['measurement'] = df['measurement'].astype(str).str.extract(r'(\d+)')[0].astype(int)

participants = list(PALETTE.keys())
colors = [PALETTE[p] for p in participants]
x = np.arange(len(participants))
rng = np.random.default_rng(42)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {name}")


def bar_with_points(ax, column, ylabel, zero_line=False, by_session=False):
    """Bar = mean, error bar = SD, dots = single contractions.
    by_session=True: error bar = SD of session means, dots = session means."""
    means = [df[df.contestant == p][column].mean() for p in participants]
    if by_session:
        smeans = {p: df[df.contestant == p].groupby('measurement')[column].mean().values
                  for p in participants}
        sds = [smeans[p].std(ddof=1) for p in participants]
    else:
        sds = [df[df.contestant == p][column].std() for p in participants]
    ax.bar(x, means, color=colors, width=0.55, zorder=3,
           edgecolor='white', linewidth=0.8, alpha=0.85)
    ax.errorbar(x, means, yerr=sds, fmt='none', color='#333333',
                capsize=5, capthick=1.3, linewidth=1.3, zorder=4)
    for i, p in enumerate(participants):
        vals = smeans[p] if by_session else df[df.contestant == p][column].values
        jitter = rng.uniform(-0.17, 0.17, len(vals))
        ax.scatter(i + jitter, vals, color=PALETTE[p], edgecolors='#333333',
                   s=28, zorder=5, linewidths=0.6)
    if zero_line:
        ax.axhline(0, color='#555555', linewidth=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(participants)
    ax.set_xlabel('Participant', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)


# ── Fig. 1: ΔMF per participant ────────────────────────────────
# bar = mean, error bar = SD of session means,
# small faint dots = contractions, large outlined markers = session means
fig, ax = plt.subplots(figsize=(8, 5))
for i, p in enumerate(participants):
    d = df[df.contestant == p]
    sm = d.groupby('measurement')['delta_mf'].mean()
    mean, sd = d['delta_mf'].mean(), sm.std(ddof=1)
    ax.bar(i, mean, color=PALETTE[p], width=0.6, zorder=3,
           edgecolor='white', linewidth=0.8, alpha=0.35)
    ax.errorbar(i, mean, yerr=sd, fmt='none', color='#333333',
                capsize=6, capthick=1.4, linewidth=1.4, zorder=4)
    offs = np.linspace(-0.18, 0.18, len(sm))
    for (m, v), o in zip(sm.items(), offs):
        c = d[d.measurement == m]['delta_mf'].values
        ax.scatter(np.full(len(c), i + o), c, color=PALETTE[p], s=12,
                   alpha=0.45, linewidths=0, zorder=5)
        ax.scatter(i + o, v, color=PALETTE[p], edgecolors='#222222',
                   s=55, linewidths=1.0, zorder=6, marker='D')
ax.axhline(0, color='#555555', linewidth=1.0, zorder=2)
ax.set_xticks(x); ax.set_xticklabels(participants)
ax.set_xlabel('Participant', fontsize=11); ax.set_ylabel('ΔMF [%]', fontsize=11)
ax.legend(handles=[
    Line2D([], [], marker='D', ls='', color='grey', markeredgecolor='#222222', markersize=7, label='Session mean'),
    Line2D([], [], marker='o', ls='', color='grey', alpha=0.45, markersize=4, label='Single contraction')],
    loc='lower right', fontsize=9, frameon=False)
save(fig, 'fig1_delta_mf_per_participant.pdf')


# ── Fig. 1b: ΔMF per session for each participant ────────
# session mean ± SD of its three contractions; small dots = contractions
sess = (df.groupby(['contestant', 'measurement'])['delta_mf']
          .agg(['mean', 'std']).reset_index())
fig, ax = plt.subplots(figsize=(9, 5))
offsets = {1: -0.22, 2: 0.0, 3: 0.22}
for i, p in enumerate(participants):
    for m in (1, 2, 3):
        row = sess[(sess.contestant == p) & (sess.measurement == m)]
        if row.empty:
            continue
        xm = i + offsets[m]
        vals = df[(df.contestant == p) & (df.measurement == m)]['delta_mf'].values
        ax.scatter(np.full(len(vals), xm), vals, color=PALETTE[p], s=14,
                   alpha=0.45, zorder=3, linewidths=0)
        ax.errorbar(xm, row['mean'].iloc[0], yerr=row['std'].iloc[0],
                    fmt=SESSION_MARKERS[m], color=PALETTE[p], markersize=7,
                    markeredgecolor='#333333', markeredgewidth=0.7,
                    ecolor='#555555', capsize=3, linewidth=1.0, zorder=4)
ax.axhline(0, color='#555555', linewidth=1.0, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(participants)
ax.set_xlabel('Participant', fontsize=11)
ax.set_ylabel('ΔMF [%]', fontsize=11)
handles = [Line2D([0], [0], marker=SESSION_MARKERS[m], color='w',
                  markerfacecolor='#999999', markeredgecolor='#333333',
                  markersize=8, label=f'Session {m}') for m in (1, 2, 3)]
ax.legend(handles=handles, frameon=False, fontsize=9, loc='lower left')
save(fig, 'fig1b_delta_mf_per_session.pdf')


# ── Fig. 2: ΔMF across contractions within each session ────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
for ax_idx, meas in enumerate([1, 2, 3]):
    ax = axes[ax_idx]
    ax.axhline(0, color='#555555', linewidth=1.0, zorder=2)
    for p in participants:
        sub = df[(df.contestant == p) & (df.measurement == meas)].sort_values('contraction')
        if sub.empty:
            continue
        pos = np.arange(1, len(sub) + 1)
        ax.plot(pos, sub['delta_mf'].values, color=PALETTE[p], linewidth=1.8,
                marker='o', markersize=6, markeredgecolor='white',
                markeredgewidth=0.8, zorder=3)
    ax.text(0.5, 1.02, f'Session {meas}', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=11)
    ax.set_xlabel('Contraction number', fontsize=10)
    ax.set_xticks([1, 2, 3])
    if ax_idx == 0:
        ax.set_ylabel('ΔMF [%]', fontsize=10)
legend_patches = [mpatches.Patch(color=PALETTE[p], label=p) for p in participants]
fig.legend(handles=legend_patches, loc='lower center', ncol=7, fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, -0.07))
save(fig, 'fig2_delta_mf_per_contraction.pdf')


# ── Fig. 2b: RMS per participant ─────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
bar_with_points(ax, 'rms_mean', 'RMS [mV]')
ax.set_ylim(bottom=0)
save(fig, 'fig2b_rms_per_participant.pdf')


# ── Fig. 2c: RMS – contraction 1 vs 3 in each session ────
pairs = df[df.contraction.isin([1, 3])].pivot_table(
    index=['contestant', 'measurement'], columns='contraction', values='rms_mean').dropna()
fig, ax = plt.subplots(figsize=(6, 5))
for (p, m), row in pairs.iterrows():
    ax.plot([1, 3], [row[1], row[3]], color=PALETTE[p], marker='o',
            markersize=6, linewidth=1.4, markeredgecolor='white', zorder=3)
ax.set_xticks([1, 3])
ax.set_xticklabels(['Contraction 1', 'Contraction 3'])
ax.set_xlim(0.5, 3.5)
ax.set_ylabel('RMS [mV]', fontsize=11)
ax.legend(handles=legend_patches, frameon=False, fontsize=8, ncol=1,
          loc='center left', bbox_to_anchor=(1.0, 0.5))
save(fig, 'fig2c_rms_c1_vs_c3.pdf')


# ── Fig. 3: HR and RMSSD per participant ───────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
bar_with_points(ax1, 'HR', 'HR [bpm]')
ax1.set_ylim(bottom=0)
bar_with_points(ax2, 'RMSSD', 'RMSSD [ms]')
ax2.set_ylim(bottom=0)
ax1.text(0.0, 1.03, '(a)', transform=ax1.transAxes, fontsize=11)
ax2.text(0.0, 1.03, '(b)', transform=ax2.transAxes, fontsize=11)
save(fig, 'fig3_hrv_per_participant.pdf')


# ── Fig. 3b: SDNN per participant ────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
bar_with_points(ax, 'SDNN', 'SDNN [ms]')
ax.set_ylim(bottom=0)
save(fig, 'fig3b_sdnn_per_participant.pdf')


# ── Fig. 3c: HR and RMSSD across contractions 1–3 ────────
full = df.groupby(['contestant', 'measurement']).filter(lambda g: len(g) == 3)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, col, lab in [(ax1, 'HR', 'HR [bpm]'), (ax2, 'RMSSD', 'RMSSD [ms]')]:
    for (p, m), g in full.groupby(['contestant', 'measurement']):
        g = g.sort_values('contraction')
        ax.plot(g['contraction'], g[col], color=PALETTE[p], alpha=0.35,
                linewidth=1.0, zorder=2)
    st = full.groupby('contraction')[col].agg(['mean', 'std'])
    ax.errorbar(st.index, st['mean'], yerr=st['std'], color='#222222',
                marker='o', markersize=7, capsize=5, linewidth=2.0, zorder=4)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel('Contraction number', fontsize=11)
    ax.set_ylabel(lab, fontsize=11)
ax1.text(0.0, 1.03, '(a)', transform=ax1.transAxes, fontsize=11)
ax2.text(0.0, 1.03, '(b)', transform=ax2.transAxes, fontsize=11)
save(fig, 'fig3c_hr_rmssd_per_contraction.pdf')


# ── Fig. 4: mean ΔMF vs mean RMSSD ─────────────────────────────
agg = df.groupby('contestant')[['delta_mf', 'RMSSD']].mean().reindex(participants)
fig, ax = plt.subplots(figsize=(7, 5))
for p, row in agg.iterrows():
    ax.scatter(row['delta_mf'], row['RMSSD'], color=PALETTE[p], s=110,
               zorder=4, edgecolors='#333333', linewidths=0.8)
    ax.annotate(p, (row['delta_mf'], row['RMSSD']), xytext=(7, 5),
                textcoords='offset points', fontsize=10, color='#222222')
ax.axvline(0, color='#bbbbbb', linewidth=0.9, zorder=1)
ax.set_xlabel('Mean ΔMF [%]', fontsize=11)
ax.set_ylabel('Mean RMSSD [ms]', fontsize=11)
save(fig, 'fig4_scatter_dmf_rmssd.pdf')


# ── Fig. 5: R-peak count per contraction (QC) ──────────────────
qc = df.groupby('contestant')['n_R_peaks'].agg(['mean', 'min', 'max']).reindex(participants)
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x, qc['mean'], color=colors, width=0.55, zorder=3, edgecolor='white')
ax.errorbar(x, qc['mean'], yerr=[qc['mean'] - qc['min'], qc['max'] - qc['mean']],
            fmt='none', color='#333333', capsize=5, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(participants)
ax.set_xlabel('Participant', fontsize=11)
ax.set_ylabel('Detected R-peaks per contraction', fontsize=11)
save(fig, 'fig5_qc_r_peaks.pdf')


# ── Per-session summary table ────────────────────────────
sess_tab = (df.groupby(['contestant', 'measurement'])
              .agg(dmf_mean=('delta_mf', 'mean'), dmf_sd=('delta_mf', 'std'),
                   rms_mean=('rms_mean', 'mean'), hr_mean=('HR', 'mean'),
                   rmssd_mean=('RMSSD', 'mean'))
              .round(2))
sess_tab.to_csv(out.parent / 'per_session_summary.csv')
print("✓ per_session_summary.csv")

print(f"\nAll figures saved in: {out.relative_to(ROOT)}")