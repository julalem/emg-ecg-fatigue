# EMG/ECG fatigue analysis

Code for the engineering (bachelor) thesis:

**Development of a procedure for identifying the level of fatigue and physiological activity based on ECG and EMG signals**

- Author: Julia Garbera
- Wrocław University of Science and Technology, 2026
- Supervisor: dr inż. Wioletta Nowak

The project detects isometric contractions of the biceps brachii in surface EMG,
computes EMG indicators of fatigue (median frequency, MF, and its relative change, ΔMF) and amplitude (RMS),
and computes heart rate and heart rate variability (HR, RMSSD, SDNN) from ECG
recorded at the same time. It contains the batch scripts used for the thesis results
and an interactive Streamlit application.

## Study design

- 7 participants (P1–P7), BIOPAC MP36, sampling frequency 1000 Hz
- sEMG of the biceps brachii + ECG
- isometric elbow flexion at 90°, fixed load: 3 kg (women) / 5 kg (men), no MVC normalisation
- 3 sessions per participant (P4: 2 sessions), each with 3 contractions of 60 s separated by 60 s of rest
- 60 contractions in total (20 sessions)

## Method (as in the thesis)

| Step | Parameters |
|---|---|
| EMG filtering | Butterworth 4th order band-pass 20–450 Hz, zero-phase (`filtfilt`) |
| ECG filtering | Butterworth 4th order band-pass 0.5–35 Hz + 50 Hz notch (Q = 30), zero-phase |
| Contraction detection | RMS envelope in 100 ms bins, 1 s smoothing; T_on = P10 + 0.20·(P95 − P10), T_off = P10 + 0.15·(P95 − P10); end after ≥ 2 s below T_off; gaps ≤ 4 s merged; segments 50–80 s |
| Splitting of long segments | at the envelope minimum in the central 30–70 % of the segment (batch scripts: always; application: only if that minimum is below T_off) |
| MF / ΔMF | 1 s windows, 50 % overlap, Hann periodogram, band 20–450 Hz; ΔMF from the mean MF of the first 5 and the last 5 windows |
| R-peaks (per contraction) | polarity check, height = 80th percentile, distance ≥ 350 ms, prominence = 0.5·SD; RR intervals kept within 300–2000 ms |
| HRV | HR, RMSSD, SDNN |
| Validation | automatic vs manual boundaries, contractions paired by time overlap |

## Repository structure

| File / folder | Description |
|---|---|
| `emg_ecg_analysis.py` | Core module and batch analysis: loading BIOPAC files, filtering, automatic contraction detection, RMS/MF/ΔMF, R-peaks and HRV. Writes `results/all_results.csv`. The other scripts import its functions. |
| `generate_manual_results.py` | Computes the same metrics on the manually annotated boundaries (`data/manual_annotations.csv`). Writes `results/all_results_manual.csv` (the final results used in the thesis). |
| `validate_detection.py` | Compares automatic and manual contraction boundaries (pairing by time overlap). |
| `stats.py` | Statistical analysis: descriptive statistics, Wilcoxon signed-rank, Friedman, sign test, Spearman correlation, CV%. |
| `make_charts.py` | Thesis figures fig1–fig5 (PDF) and `results/per_session_summary.csv`. |
| `make_mf_timecourse.py` | Thesis figure fig6: MF time course of one participant over three sessions. Needs the raw recordings. |
| `ecg_waveform_figure.py` | Schematic ECG waveform for the theoretical part (synthetic signal, `results/ecg_wave.pdf`). |
| `app.py` | Streamlit application (English / Polish interface): upload of recordings, automatic detection, manual correction of the boundaries, metrics, session comparison, multi-participant dashboard, CSV export. |
| `data/manual_annotations.csv` | Manually annotated contraction boundaries [s] (participant, session, contraction, start, end). |
| `results/` | Results tables (anonymised, P1–P7) and thesis figures. |

## Data

**The raw recordings are not included in this repository** (participant data).
The results tables in `results/` and the manual annotations in `data/manual_annotations.csv`
are included, so `validate_detection.py`, `stats.py` and `make_charts.py` can be run without them.

To process recordings, put the BIOPAC MP36 text exports (AcqKnowledge, tab-separated:
header lines, then time [min], EMG [mV], ECG [mV]) in `data/raw/`, named

```
P1 - SESSION 1.txt
P1 - SESSION 2.txt
...
```

Recordings named with another code (`<code> - SESSION <n>.txt`) need a mapping file
`private/participant_map.csv` (not part of the repository):

```
code,participant
<code>,P1
...
```

## Installation

Python 3.10 or newer (tested with Python 3.14, NumPy 2.5, SciPy 1.18, pandas 3.0, matplotlib 3.11, Streamlit 1.59, Plotly 6.9).

```bash
git clone https://github.com/julalem/emg-ecg-fatigue.git
cd emg-ecg-fatigue
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Without raw data (from the included results):

```bash
python validate_detection.py   # 58/60 detected, median boundary error 0.10 s onset / 0.45 s offset
python stats.py                # statistical tests
python make_charts.py          # figures fig1-fig5
python ecg_waveform_figure.py  # schematic ECG figure
```

With raw data in `data/raw/` (full pipeline, regenerates the results tables):

```bash
python emg_ecg_analysis.py         # automatic detection -> results/all_results.csv
python generate_manual_results.py  # manual boundaries  -> results/all_results_manual.csv
python validate_detection.py
python stats.py
python make_charts.py
python make_mf_timecourse.py       # figure fig6
```

Interactive application:

```bash
streamlit run app.py
```

## License

MIT License – see `LICENSE`.
