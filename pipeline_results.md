# HMM Activity Recognition — Pipeline Results

## Pipeline Complete ✅

The full pipeline ran successfully on real accelerometer data.

## Classification Results

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | **89.3%** |
| **Macro F1-Score** | **89.4%** |

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Running | 1.000 | 0.857 | 0.923 | 21 |
| Standing | 0.756 | 0.954 | 0.844 | 65 |
| Walking | 0.963 | 0.872 | 0.915 | 148 |

> **Note:** The main confusion is between **standing** and **walking** (19 walking windows misclassified as standing). This is expected since slow walking can resemble standing in short windows.

## Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## Raw Accelerometer Signals

![Raw Signals](results/raw_signals.png)

## Filtered Signal Comparison

![Standing Filter](results/filter_comparison_standing.png)

![Walking Filter](results/filter_comparison_walking.png)

![Running Filter](results/filter_comparison_running.png)

## Magnitude Distributions

![Magnitude Distributions](results/magnitude_distributions.png)

## Log-Likelihood Scores

![Log-Likelihood Scores](results/log_likelihood_scores.png)

## Mixed Data Predictions

![Mix Predictions](results/mix_predictions_timeline.png)

## Data Summary

| Activity | Samples | Duration | Sampling Rate | Magnitude (mean±std) |
|----------|---------|----------|---------------|---------------------|
| Standing | 1,654 | 684.7s | ~5 Hz | 1.005 ± 0.043 |
| Walking | 3,718 | 903.1s | ~5 Hz | 1.043 ± 0.376 |
| Running | 554 | 110.4s | ~5 Hz | 1.940 ± 1.753 |

## Pipeline Configuration

| Parameter | Value |
|-----------|-------|
| Hidden states | 4 |
| Covariance type | full |
| EM iterations | 100 |
| Random restarts | 5 |
| Window size | 2.0s (10 samples) |
| Window overlap | 50% |
| Filter | Moving average (window=5) |
| Features | x, y, z, magnitude (4D) |
| Train/test split | 80/20 stratified |

## Generated Files

### Results
- `results/raw_signals.png` — Raw accelerometer plots per activity
- `results/filter_comparison_*.png` — Raw vs filtered comparison
- `results/magnitude_distributions.png` — Magnitude histograms
- `results/confusion_matrix.png` — Classification confusion matrix
- `results/log_likelihood_scores.png` — Model scores per test window
- `results/mix_predictions_timeline.png` — Predictions on mixed data

### Models
- `models/hmm_standing.pkl`, `hmm_walking.pkl`, `hmm_running.pkl` — Trained HMMs
- `models/scaler.pkl` — Fitted StandardScaler
- `models/metadata.pkl` — Model configuration

## Source Modules

| File | Purpose |
|------|---------|
| `src/data_loader.py` | CSV parsing, auto-detect activity files |
| `src/preprocessing.py` | Moving average, magnitude, windowing, normalization |
| `src/hmm_classifier.py` | One-model-per-class GaussianHMM classifier |
| `src/evaluation.py` | Metrics, confusion matrix, train/test split |
| `src/visualization.py` | All plotting utilities |
| `scripts/run_pipeline.py` | End-to-end pipeline script |
