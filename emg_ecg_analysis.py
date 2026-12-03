"""
Batch EMG/ECG analysis of BIOPAC MP36 recordings.

For every recording in data/raw/ the script:
  1. filters EMG (Butterworth 4th order, 20-450 Hz) and ECG (0.5-35 Hz + 50 Hz notch),
  2. detects contractions automatically from the EMG RMS envelope (hysteresis),
  3. computes RMS, MF and Delta MF of each contraction (1 s windows, 50 % overlap),
  4. computes HR, RMSSD and SDNN from R-peaks in the ECG of each contraction,
and saves one row per contraction to results/all_results.csv.

The other scripts import the functions defined here.

Usage:
  python emg_ecg_analysis.py
"""
import csv
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch, find_peaks

# Paths (relative to the repository root)
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
PARTICIPANT_MAP_FILE = ROOT / "private" / "participant_map.csv"

# Constants
FS   = 1000   # sampling frequency [Hz]
WIN  = 1000   # MF analysis window: 1 s = 1000 samples
STEP = 500    # window step: 50 % overlap


# Participant codes
def load_participant_map(path=PARTICIPANT_MAP_FILE):
    """
    Reads the private mapping from recording file codes to anonymous
    participant labels (P1-P7). The file is not part of the repository;
    it is a CSV with the columns: code,participant
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create it with the columns 'code,participant' "
            f"(see README), or name the recordings 'P1 - SESSION 1.txt' etc.")
    with open(path, newline="", encoding="utf-8") as f:
        return {row["code"].strip(): row["participant"].strip()
                for row in csv.DictReader(f)}


def parse_recording_name(filepath, participant_map):
    """
    '<code> - SESSION <n>.txt' -> (participant label, session number).
    A file already named with the anonymous label ('P1 - SESSION 1.txt')
    is accepted without a mapping.
    """
    stem = Path(filepath).stem
    code = stem.split(" - ")[0].strip()
    session = int(stem.split("SESSION")[-1].strip().replace("_", ""))
    if re.fullmatch(r"P\d+", code):
        return code, session
    if code not in participant_map:
        raise KeyError(f"'{Path(filepath).name}': code missing in {PARTICIPANT_MAP_FILE.name}")
    return participant_map[code], session


# Load files
def load_biopac(filepath):
    """
    Loads a BIOPAC MP36 text export (AcqKnowledge, tab-separated):
    header lines, then 3 columns: time [min], EMG [mV], ECG [mV].
    Lines that are not three numbers (header, sample counts) are skipped.
    """
    data = []
    skipped = 0
    with open(filepath) as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            parts = line.strip().split('\t')
            if len(parts) < 3:
                skipped += 1
                continue
            try:
                data.append((float(parts[0].replace(',', '.')),
                             float(parts[1].replace(',', '.')),
                             float(parts[2].replace(',', '.'))))
            except ValueError:
                skipped += 1

    if skipped > 5:
        print(f"  Warning: {Path(filepath).name}: skipped {skipped} lines")

    data = np.array(data)
    if len(data) == 0:
        raise ValueError(f"No data in {Path(filepath).name}")

    # Time from the sample index (the BIOPAC time column in minutes has only
    # 6 significant digits; at t = 5 min the precision drops to ~0.6 ms).
    t_sec = np.arange(len(data)) / FS
    emg   = data[:, 1]
    ecg   = data[:, 2]

    return t_sec, emg, ecg


# Filters
def bandpass(signal, low, high, fs=FS, order=4):
    """
    Butterworth band-pass filter, zero-phase (filtfilt).
    """
    nyq = fs / 2
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

def notch_filter(signal, freq=50, fs=FS, q=30):
    """
    IIR notch filter (Q = 30) removing 50 Hz mains interference, zero-phase (filtfilt).
    """
    b, a = iirnotch(freq / (fs/2), q)
    return filtfilt(b, a, signal)

def preprocess_emg(emg):
    """
    EMG: band-pass 20-450 Hz (no notch filter).
    """
    return bandpass(emg, 20, 450)

def preprocess_ecg(ecg):
    """
    ECG: band-pass 0.5-35 Hz + 50 Hz notch.
    """
    return notch_filter(bandpass(ecg, 0.5, 35))


# EMG contraction detection
def detect_segments(emg_filt, fs=FS, win_ms=100, min_dur=50.0, max_dur=80.0,
                    T_on_factor=0.20, T_off_factor=0.15, min_off_time_s=2.0, max_gap_s=4.0):
    """
    Hysteresis-based contraction detection on the EMG RMS envelope.

    - RMS envelope in 100 ms bins, smoothed with a 1 s moving average,
    - T_on  = P10 + 0.20 (P95 - P10), T_off = P10 + 0.15 (P95 - P10),
    - a contraction ends after at least 2 s below T_off,
    - gaps of at most 4 s are merged,
    - segments shorter than min_dur are rejected; segments longer than
      max_dur are split at the envelope minimum in the central 30-70 %
      of the segment.

    Returns (segments as (start, end) sample indices, (T_on, T_off, baseline),
    envelope times [s], RMS envelope).
    """
    win = int(win_ms / 1000 * fs)
    rms_env = np.array([
        np.sqrt(np.mean(emg_filt[i:i + win] ** 2))
        for i in range(0, len(emg_filt) - win, win)
    ])
    t_env = np.arange(len(rms_env)) * win / fs
    bin_s = win / fs

    # 1. Envelope smoothing (1 s moving average)
    smooth_n = max(1, int(round(1.0 / bin_s)))
    smooth = np.convolve(rms_env, np.ones(smooth_n) / smooth_n, mode='same')

    # 2. Adaptive threshold estimation
    baseline = np.percentile(smooth, 10)
    peak_level = np.percentile(smooth, 95)
    amplitude = max(peak_level - baseline, 1e-6)

    # 3. Two thresholds (hysteresis)
    T_on = baseline + (amplitude * T_on_factor)
    T_off = baseline + (amplitude * T_off_factor)

    # 4. Hysteresis state machine
    segments = []
    state = "rest"
    start_idx = 0
    off_counter = 0
    min_off_bins = max(1, int(round(min_off_time_s / bin_s)))

    for i, val in enumerate(smooth):
        if state == "rest":
            if val > T_on:
                state = "active"
                start_idx = i
                off_counter = 0
        else:  # state == "active"
            if val < T_off:
                off_counter += 1
                if off_counter >= min_off_bins:
                    end_idx = i - off_counter + 1
                    segments.append((start_idx, end_idx))
                    state = "rest"
            else:
                off_counter = 0

    if state == "active":
        segments.append((start_idx, len(smooth) - 1))

    # 5. Merge short gaps between segments
    gap_bins = int(round(max_gap_s / bin_s))
    merged = []
    for s, e in segments:
        if merged and s - merged[-1][1] <= gap_bins:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # 6. Duration check and splitting of too long segments
    final_segments = []
    for s, e in merged:
        dur = (e - s) * bin_s

        if dur < min_dur:
            continue

        # Too long: split at the envelope minimum in the central 30-70 %
        if dur > max_dur:
            s_search = s + int((e - s) * 0.3)
            e_search = s + int((e - s) * 0.7)
            if e_search > s_search:
                cut_idx = s_search + np.argmin(smooth[s_search:e_search])
                final_segments.append((s * win, cut_idx * win))
                final_segments.append((cut_idx * win, min(e * win, len(emg_filt))))
                continue

        final_segments.append((s * win, min(e * win, len(emg_filt))))

    return final_segments, (T_on, T_off, baseline), t_env, rms_env


# EMG analysis
def compute_rms(signal):
    """
    RMS of the whole signal segment.
    """
    return np.sqrt(np.mean(signal**2))

def compute_mf(signal, fs=FS, low=20, high=450):
    """
    Median frequency (MF) of one window: Hann-windowed periodogram
    (welch with nperseg equal to the window length, i.e. one segment),
    MF = frequency dividing the power in the 20-450 Hz band into two equal halves.
    """
    freqs, psd = welch(signal, fs=fs, nperseg=min(len(signal), 1000))
    mask = (freqs >= low) & (freqs <= high)
    fm, pm = freqs[mask], psd[mask]
    if pm.sum() == 0:
        return 0
    cum    = np.cumsum(pm)
    mf_idx = np.searchsorted(cum, cum[-1]/2)
    return fm[min(mf_idx, len(fm)-1)]


def emg_window_metrics(seg):
    """
    RMS and MF in 1 s windows with 50 % overlap. Returns (mean RMS,
    MF_start, MF_end, Delta MF [%]); MF_start / MF_end = mean MF of the
    first / last 5 windows.
    """
    rms_w, mf_w = [], []
    for start in range(0, len(seg) - WIN, STEP):
        chunk = seg[start:start + WIN]
        rms_w.append(compute_rms(chunk))
        mf_w.append(compute_mf(chunk))

    mf_w     = np.array(mf_w)
    mf_start = np.mean(mf_w[:5])  if len(mf_w) >= 5 else mf_w[0]
    mf_end   = np.mean(mf_w[-5:]) if len(mf_w) >= 5 else mf_w[-1]
    delta_mf = (mf_end - mf_start) / mf_start * 100
    return float(np.mean(rms_w)), float(mf_start), float(mf_end), float(delta_mf)


# HRV analysis (ECG)
def hrv_features(ecg_filt, fs=FS):
    """
    Detects R-peaks in an ECG segment and computes:
      HR    = heart rate [bpm]
      RMSSD = root mean square of successive RR differences [ms]
      SDNN  = standard deviation of RR intervals [ms]
    R-peaks: polarity check, height = 80th percentile, distance >= 350 ms,
    prominence = 0.5 SD; RR intervals kept within 300-2000 ms.
    """
    # 1. Polarity check (R-peaks should be the largest positive deflection)
    if abs(np.min(ecg_filt)) > abs(np.max(ecg_filt)):
        ecg_filt = -ecg_filt

    # 2. R-peak detection
    thr = np.percentile(ecg_filt, 80)
    peaks, _ = find_peaks(
        ecg_filt,
        height=thr,
        distance=int(0.35 * fs),   # min. 350 ms -> max. ~170 bpm
        prominence=np.std(ecg_filt) * 0.5
    )

    if len(peaks) < 3:
        return {'HR': None, 'RMSSD': None, 'SDNN': None, 'n_peaks': len(peaks)}

    rr = np.diff(peaks) / fs * 1000
    rr = rr[(rr > 300) & (rr < 2000)]

    if len(rr) < 2:
        return {'HR': None, 'RMSSD': None, 'SDNN': None, 'n_peaks': len(peaks)}

    return {
        'HR':    round(60000 / np.mean(rr), 1),
        'RMSSD': round(np.sqrt(np.mean(np.diff(rr)**2)), 1),
        'SDNN':  round(np.std(rr), 1),
        'n_peaks': len(peaks),
    }


# Analysis of one file
def analyze_file(filepath):
    """
    Loads the file, filters it, detects contractions and computes RMS/MF/Delta MF + HRV.
    Returns a list of dictionaries, one per detected contraction.
    """
    t, emg_raw, ecg_raw = load_biopac(filepath)
    emg_filt = preprocess_emg(emg_raw)
    ecg_filt = preprocess_ecg(ecg_raw)

    segments, _, _, _ = detect_segments(emg_filt, min_dur=50.0, max_dur=80.0)

    results = []
    for idx, (s, e) in enumerate(segments):
        seg = emg_filt[s:e]
        if len(seg) < WIN:
            continue

        # keep only segments of the expected contraction duration (50-80 s)
        if not (50.0 <= (e - s) / FS <= 80.0):
            continue

        rms_mean, mf_start, mf_end, delta_mf = emg_window_metrics(seg)

        # HRV computed per contraction on the ECG segment
        hrv = hrv_features(ecg_filt[s:e])

        results.append({
            'contraction':  idx + 1,
            'time_start':   round(float(t[s]), 1),
            'time_end':     round(float(t[min(e, len(t)-1)]), 1),
            'duration':     round((e - s) / FS, 1),
            'rms_mean':     round(rms_mean, 4),
            'mf_start':     round(mf_start, 1),
            'mf_end':       round(mf_end, 1),
            'delta_mf':     round(delta_mf, 1),
            'HR':           hrv['HR'],
            'RMSSD':        hrv['RMSSD'],
            'SDNN':         hrv['SDNN'],
            'n_R_peaks':    hrv['n_peaks'],
        })
    return results


def main():
    files = sorted(RAW_DIR.glob("*SESSION*.txt"))
    participant_map = load_participant_map()

    print(f"Found {len(files)} files\n")
    print(f"{'Participant':<12} {'Session':>7} {'Time':>12} {'RMS':>8} "
          f"{'MF_start':>10} {'MF_end':>8} {'dMF%':>7} "
          f"{'HR':>6} {'RMSSD':>7} {'SDNN':>6}")
    print("-" * 85)

    all_results = []
    for f in files:
        participant, session = parse_recording_name(f, participant_map)
        try:
            for r in analyze_file(f):
                print(f"{participant:<12} {session:>7} "
                      f"  {r['time_start']:.0f}-{r['time_end']:.0f}s "
                      f"  {r['rms_mean']:>8} "
                      f"  {r['mf_start']:>8}  {r['mf_end']:>6}  {r['delta_mf']:>6}%"
                      f"  {r['HR']:>6}  {r['RMSSD']:>7}  {r['SDNN']:>6}")
                all_results.append({'contestant': participant, 'measurement': session, **r})
        except Exception as ex:
            print(f"{participant:<12} {session:>7}  ERROR: {ex}")

    if all_results:
        csv_path = RESULTS_DIR / "all_results.csv"
        csv_path.parent.mkdir(exist_ok=True)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nSaved: {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
