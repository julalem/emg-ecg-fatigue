"""
Statistical analysis of the results computed on the manual contraction
boundaries (results/all_results_manual.csv): descriptive statistics,
Wilcoxon signed-rank, Friedman, sign test, Spearman correlation and CV%.
The validation of the automatic detection is in validate_detection.py.

Usage:
  python stats.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ── load data ─────────────────────────────────────────────────────────────────
MANUAL_CSV = Path(__file__).resolve().parent / "results" / "all_results_manual.csv"

df = pd.read_csv(MANUAL_CSV)
# contestant column already contains P1–P7 codes
df["participant"] = df["contestant"]

SEP = "=" * 60

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.1.2 — R-PEAK VALIDATION")
print(SEP)

rp = df.groupby("participant").agg(
    n_R_peaks_mean=("n_R_peaks","mean"),
    n_R_peaks_sd  =("n_R_peaks","std"),
    HR_mean        =("HR","mean"),
    HR_sd          =("HR","std"),
).round(1)
print(rp.to_string())

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.2.1 — RMS AMPLITUDE (descriptive)")
print(SEP)

rms = df.groupby("participant").agg(
    RMS_mean=("rms_mean","mean"),
    RMS_sd  =("rms_mean","std"),
    RMS_min =("rms_mean","min"),
    RMS_max =("rms_mean","max"),
)
rms = (rms * 1000).round(1)
print(rms.to_string())

print("\nRMS contraction 1 vs contraction 3 (all sessions pooled):")
rms1 = df[df["contraction"]==1]["rms_mean"].values
rms3 = df[df["contraction"]==3]["rms_mean"].values
w, p = stats.wilcoxon(rms1, rms3)
print(f"  Wilcoxon W={w:.1f}, p={p:.4f}  (n={len(rms1)} pairs)")

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.2.2 — ΔMF DESCRIPTIVE per participant")
print(SEP)

dmf = df.groupby("participant").agg(
    dMF_mean=("delta_mf","mean"),
    dMF_sd  =("delta_mf","std"),
    dMF_min =("delta_mf","min"),
    dMF_max =("delta_mf","max"),
).round(1)
print(dmf.to_string())

print("\nOverall ΔMF across all participants:")
print(f"  mean={df['delta_mf'].mean():.1f}%, sd={df['delta_mf'].std():.1f}%, "
      f"median={df['delta_mf'].median():.1f}%")
print(f"  range [{df['delta_mf'].min():.1f}, {df['delta_mf'].max():.1f}]")
print(f"  % with ΔMF < 0: {(df['delta_mf']<0).mean()*100:.0f}%")

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.2.3 — INTRA-SESSION ΔMF DYNAMICS (Friedman + Wilcoxon)")
print(SEP)

tri = df.pivot_table(index=["participant","measurement"],
                     columns="contraction", values="delta_mf")
tri = tri.dropna()
print(f"Sessions with all 3 contractions: {len(tri)}")

c1 = tri[1].values
c2 = tri[2].values
c3 = tri[3].values

stat_f, p_f = stats.friedmanchisquare(c1, c2, c3)
print(f"\nFriedman test (C1 vs C2 vs C3): χ²={stat_f:.3f}, p={p_f:.4f}")

print("\nWilcoxon post-hoc (Bonferroni α=0.05/3=0.0167):")
for a, b, label in [(c1,c2,"C1 vs C2"), (c2,c3,"C2 vs C3"), (c1,c3,"C1 vs C3")]:
    w, p = stats.wilcoxon(a, b)
    sig = "✓ sig" if p < 0.0167 else "ns"
    print(f"  {label}: W={w:.1f}, p={p:.4f}  {sig}")

print("\nMeans per contraction position:")
for i, arr in enumerate([c1,c2,c3], 1):
    print(f"  Contraction {i}: mean={arr.mean():.1f}%, sd={arr.std():.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.2.4 — INTER-SESSION REPRODUCIBILITY (CV%)")
print(SEP)

sess_mean = df.groupby(["participant","measurement"])["delta_mf"].mean().reset_index()
cv = sess_mean.groupby("participant")["delta_mf"].agg(
    lambda x: (x.std() / abs(x.mean()) * 100) if x.mean() != 0 else np.nan
).round(1)
cv.name = "CV%_dMF"
print(cv.to_frame().to_string())

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.3.1 — HEART RATE descriptive")
print(SEP)

hr = df.groupby("participant").agg(
    HR_mean=("HR","mean"),
    HR_sd  =("HR","std"),
).round(1)
print(hr.to_string())

print("\nHR contraction 1 vs contraction 3:")
hr1 = df[df["contraction"]==1]["HR"].values
hr3 = df[df["contraction"]==3]["HR"].values
w, p = stats.wilcoxon(hr1, hr3)
print(f"  Wilcoxon W={w:.1f}, p={p:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.3.2 — RMSSD descriptive + Wilcoxon")
print(SEP)

hrv = df.groupby("participant").agg(
    RMSSD_mean=("RMSSD","mean"),
    RMSSD_sd  =("RMSSD","std"),
    SDNN_mean =("SDNN","mean"),
    SDNN_sd   =("SDNN","std"),
).round(1)
print(hrv.to_string())

print(f"\nOverall RMSSD: mean={df['RMSSD'].mean():.1f}, sd={df['RMSSD'].std():.1f} ms")

print("\nRMSSD contraction 1 vs contraction 3:")
r1 = df[df["contraction"]==1]["RMSSD"].values
r3 = df[df["contraction"]==3]["RMSSD"].values
w, p = stats.wilcoxon(r1, r3)
print(f"  Wilcoxon W={w:.1f}, p={p:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("4.4.1 — SPEARMAN CORRELATION ΔMF vs RMSSD")
print(SEP)

pp = df.groupby("participant").agg(
    dMF_mean  =("delta_mf","mean"),
    RMSSD_mean=("RMSSD",   "mean"),
    HR_mean   =("HR",      "mean"),
    RMS_mean  =("rms_mean","mean"),
    SDNN_mean =("SDNN",    "mean"),
).round(2)

rho, p_sp = stats.spearmanr(pp["dMF_mean"], pp["RMSSD_mean"])
print(f"ΔMF vs RMSSD:  ρ={rho:.3f}, p={p_sp:.4f}  (n={len(pp)})")

rho2, p2 = stats.spearmanr(pp["dMF_mean"], pp["HR_mean"])
print(f"ΔMF vs HR:     ρ={rho2:.3f}, p={p2:.4f}")

rho3, p3 = stats.spearmanr(pp["RMSSD_mean"], pp["HR_mean"])
print(f"RMSSD vs HR:   ρ={rho3:.3f}, p={p3:.4f}")

print("\nTable 4.6 — per-participant summary:")
print(pp.to_string())

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SIGN TEST — participants with mean ΔMF < 0")
print(SEP)

n_neg = int((pp["dMF_mean"] < 0).sum())
result = stats.binomtest(n_neg, len(pp), 0.5, alternative='two-sided')
print(f"{n_neg} of {len(pp)} participants with mean ΔMF < 0: p = {result.pvalue:.4f}")

