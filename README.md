# HMM-Based Activity Recognition from Accelerometer Data

Classify human activities (standing, walking, running) from smartphone accelerometer data using Hidden Markov Models with the Expectation-Maximization (Baum-Welch) algorithm.

## Results

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | 89.3% |
| **Macro F1-Score** | 89.4% |

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Running | 1.000 | 0.857 | 0.923 |
| Standing | 0.756 | 0.954 | 0.844 |
| Walking | 0.963 | 0.872 | 0.915 |

## Project Structure

```
ActivityRecognitionApp/
├── data/                    # Accelerometer CSV data files
│   ├── Stand.csv.txt        # Standing activity recordings
│   ├── Walk.csv.txt         # Walking activity recordings
│   ├── Run.csv.txt          # Running activity recordings
│   └── Mix.csv.txt          # Mixed activities for testing
├── src/                     # Source modules
│   ├── data_loader.py       # CSV parsing & data loading
│   ├── preprocessing.py     # Filtering, windowing, normalization
│   ├── hmm_classifier.py    # HMM classifier (one model per class)
│   ├── evaluation.py        # Metrics & classification reports
│   └── visualization.py     # Plotting utilities
├── scripts/
│   └── run_pipeline.py      # End-to-end pipeline script
├── models/                  # Saved trained HMM models
├── results/                 # Output figures and reports
└── requirements.txt         # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the full pipeline:
```bash
python scripts/run_pipeline.py
```

With options:
```bash
python scripts/run_pipeline.py --n_states 4 --window_sec 2.0 --overlap 0.5
```

With hyperparameter tuning:
```bash
python scripts/run_pipeline.py --tune
```

## Methodology

1. **Data Collection**: Accelerometer data recorded using iOS Accelerometer app at ~5 Hz
2. **Preprocessing**: Moving average filter (window=5), magnitude feature, 2-second windows with 50% overlap
3. **Model**: One `GaussianHMM` per activity class (4 hidden states, full covariance, 5 random restarts)
4. **Training**: EM (Baum-Welch) algorithm via `hmmlearn`
5. **Classification**: Sequence scored against all 3 models; highest log-likelihood wins
6. **Evaluation**: 80/20 train/test split, stratified by activity