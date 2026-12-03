"""
Schematic ECG waveform (P, Q, R, S, T and the R-R interval) used in the
theoretical part of the thesis. The signal is synthetic (sum of Gaussians);
no recorded data are used.

Output: results/ecg_wave.pdf

Usage:
  python ecg_waveform_figure.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_FILE = Path(__file__).resolve().parent / "results" / "ecg_wave.pdf"


def gauss(t, mu, sigma, amp):
    return amp * np.exp(-((t - mu)**2) / (2 * sigma**2))


def ecg_waveform():
    t = np.linspace(0, 1, 1000)
    signal = np.zeros_like(t)

    # first beat: P, Q, R, S, T
    signal += gauss(t, 0.15, 0.025, 0.15)
    signal += gauss(t, 0.275, 0.008, -0.10)
    signal += gauss(t, 0.30, 0.010, 1.00)
    signal += gauss(t, 0.325, 0.008, -0.15)
    signal += gauss(t, 0.45, 0.040, 0.25)

    # second beat (P, Q, R, S) for the R-R interval
    signal += gauss(t, 0.75, 0.025, 0.15)
    signal += gauss(t, 0.875, 0.008, -0.10)
    signal += gauss(t, 0.90, 0.010, 1.00)
    signal += gauss(t, 0.925, 0.008, -0.15)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(t, signal, color='#c0392b', linewidth=1.8)

    # Labels
    ax.annotate('P', xy=(0.15, 0.15), xytext=(0.10, 0.35),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate('Q', xy=(0.275, -0.10), xytext=(0.23, -0.30),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate('R', xy=(0.30, 1.00), xytext=(0.33, 1.05),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate('S', xy=(0.325, -0.15), xytext=(0.37, -0.32),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate('T', xy=(0.45, 0.25), xytext=(0.50, 0.42),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))

    # R-R interval arrow
    ax.annotate('', xy=(0.90, -0.45), xytext=(0.30, -0.45),
                arrowprops=dict(arrowstyle='<->', color='#2c3e50', lw=1.5))
    ax.text(0.60, -0.52, 'R–R interval', ha='center', fontsize=10, color='#2c3e50')

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.65, 1.25)
    ax.set_xlabel('Time (a.u.)', fontsize=10)
    ax.set_ylabel('Amplitude (a.u.)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {OUT_FILE.name}")


if __name__ == "__main__":
    ecg_waveform()
