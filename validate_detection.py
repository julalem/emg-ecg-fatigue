"""
Validation of the automatic contraction detection against the manual annotation.

Each manually annotated contraction is paired with the automatically detected
contraction (same participant and session) that overlaps it most in time.
Boundary errors are the absolute differences of the onset and offset times.

Input:
  results/all_results.csv         (automatic detection, emg_ecg_analysis.py)
  results/all_results_manual.csv  (manual boundaries, generate_manual_results.py)

Usage:
  python validate_detection.py
"""
import pandas as pd

import emg_ecg_analysis as A

AUTO_CSV = A.RESULTS_DIR / "all_results.csv"
MANUAL_CSV = A.RESULTS_DIR / "all_results_manual.csv"


def overlap_match(manual, auto):
    """
    Pairs every manual contraction with the automatic contraction of the same
    session that overlaps it most. Manual contractions without any overlap
    are not paired.
    """
    pairs = []
    for _, mr in manual.iterrows():
        best_ov, best_ar = -1, None
        for _, ar in auto[auto.measurement == mr.measurement].iterrows():
            ov = max(0, min(mr.time_end, ar.time_end) - max(mr.time_start, ar.time_start))
            if ov > best_ov:
                best_ov, best_ar = ov, ar
        if best_ar is not None and best_ov > 0:
            pairs.append({
                'participant': mr.participant,
                'err_start': abs(best_ar.time_start - mr.time_start),
                'err_end':   abs(best_ar.time_end   - mr.time_end),
            })
    return pd.DataFrame(pairs)


def evaluate(auto_csv=AUTO_CSV, manual_csv=MANUAL_CSV):
    manual = pd.read_csv(manual_csv).rename(columns={'contestant': 'participant'})
    auto = pd.read_csv(auto_csv).rename(columns={'contestant': 'participant'})

    matched, table = [], []
    for p in sorted(manual.participant.unique()):
        m = manual[manual.participant == p]
        a = auto[auto.participant == p]
        mp = overlap_match(m, a)
        matched.append(mp)
        table.append({
            'participant':    p,
            'total_manual':   len(m),
            'total_auto':     len(a),
            'matched':        len(mp),
            'mean_err_start': round(mp.err_start.mean(), 2) if len(mp) else float('nan'),
            'mean_err_end':   round(mp.err_end.mean(), 2) if len(mp) else float('nan'),
        })
    merged = pd.concat(matched, ignore_index=True)

    print(f"Contractions manual (ground truth): {len(manual)}")
    print(f"Contractions auto detected:         {len(auto)}")
    print(f"Matched pairs:                      {len(merged)}")
    print(f"Median |error| start: {merged['err_start'].median():.2f} s  "
          f"(mean {merged['err_start'].mean():.2f}, max {merged['err_start'].max():.2f})")
    print(f"Median |error| end:   {merged['err_end'].median():.2f} s  "
          f"(mean {merged['err_end'].mean():.2f}, max {merged['err_end'].max():.2f})")
    print("\nPer participant:")
    print(pd.DataFrame(table).to_string(index=False))
    return merged


if __name__ == "__main__":
    evaluate()
