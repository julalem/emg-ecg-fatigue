"""
Final results (RMS, MF, Delta MF, HR, RMSSD, SDNN) computed on the manually
annotated contraction boundaries (data/manual_annotations.csv) instead of
the automatic detection. The metrics are computed with the same functions
as in emg_ecg_analysis.py.

Output: results/all_results_manual.csv (one row per contraction)

Usage:
  python generate_manual_results.py
"""
from pathlib import Path

import pandas as pd

import emg_ecg_analysis as A

ANNOTATIONS_FILE = A.ROOT / "data" / "manual_annotations.csv"
OUT_FILE = A.RESULTS_DIR / "all_results_manual.csv"


def generate_results(data_dir=A.RAW_DIR, annotations_file=ANNOTATIONS_FILE, out_file=OUT_FILE):
    print(f"Loading manual annotations from: {Path(annotations_file).name}")
    truth = pd.read_csv(annotations_file)
    participant_map = A.load_participant_map()

    files = sorted(Path(data_dir).glob("*SESSION*.txt"))
    if not files:
        print(f"No *SESSION*.txt files found in {data_dir}")
        return

    results = []
    for f in files:
        p, s = A.parse_recording_name(f, participant_map)

        # annotations for this participant and session
        segs = truth[(truth['participant'] == p) & (truth['session'] == s)]
        if segs.empty:
            print(f"  No annotations for {p} session {s} - skipping.")
            continue

        try:
            t, emg, ecg = A.load_biopac(f)
            emg_filt = A.preprocess_emg(emg)
            ecg_filt = A.preprocess_ecg(ecg)

            for _, row in segs.iterrows():
                start_s = row['start_s']
                end_s = row['end_s']

                start_idx = int(start_s * A.FS)
                end_idx = int(end_s * A.FS)

                emg_seg = emg_filt[start_idx:end_idx]
                ecg_seg = ecg_filt[start_idx:end_idx]

                if len(emg_seg) < A.WIN:
                    continue

                rms_mean, mf_start, mf_end, delta_mf = A.emg_window_metrics(emg_seg)
                hrv = A.hrv_features(ecg_seg)

                results.append({
                    'contestant': p,
                    'measurement': s,
                    'contraction': row['contraction'],
                    'time_start': round(start_s, 1),
                    'time_end': round(end_s, 1),
                    'duration': round(end_s - start_s, 1),
                    'rms_mean': round(rms_mean, 4),
                    'mf_start': round(mf_start, 1),
                    'mf_end': round(mf_end, 1),
                    'delta_mf': round(delta_mf, 1),
                    'HR': hrv['HR'],
                    'RMSSD': hrv['RMSSD'],
                    'SDNN': hrv['SDNN'],
                    'n_R_peaks': hrv['n_peaks']
                })

        except Exception as e:
            print(f"Error processing {p} session {s}: {e}")

    if results:
        out_path = Path(out_file)
        out_path.parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(results).to_csv(out_path, index=False)
        print(f"Results saved to: {out_path.relative_to(A.ROOT)}")
        print(f"Contractions processed: {len(results)}")
    else:
        print("No results generated.")


if __name__ == "__main__":
    generate_results()
