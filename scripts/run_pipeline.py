#!/usr/bin/env python3
"""
End-to-End Pipeline
===================
Runs the complete activity recognition pipeline:
  1. Load raw accelerometer data
  2. Preprocess (filter, magnitude, windowing)
  3. Train/test split
  4. Train HMM classifier
  5. Evaluate on held-out test windows
  6. Hyperparameter search over number of hidden states
  7. Generate all visualizations
  8. Save model and results

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --data_dir data --n_states 4 --window_sec 2.0
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    load_activity_data, extract_xyz, compute_sampling_rate, print_data_summary
)
from src.preprocessing import (
    moving_average_filter, augment_with_magnitude,
    segment_into_windows, fit_scaler, normalize_sequences
)
from src.hmm_classifier import ActivityHMMClassifier
from src.evaluation import (
    evaluate_classifier, print_evaluation_report, train_test_split_windows
)
from src.visualization import (
    plot_raw_signals, plot_preprocessed_comparison,
    plot_confusion_matrix, plot_log_likelihood_scores,
    plot_magnitude_distributions, plot_hyperparameter_search
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='HMM-based Activity Recognition Pipeline'
    )
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing accelerometer CSV files')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory for output figures and reports')
    parser.add_argument('--model_dir', type=str, default='models',
                        help='Directory to save trained models')
    parser.add_argument('--n_states', type=int, default=4,
                        help='Number of hidden states per HMM')
    parser.add_argument('--window_sec', type=float, default=2.0,
                        help='Window size in seconds')
    parser.add_argument('--overlap', type=float, default=0.5,
                        help='Window overlap fraction (0 to <1)')
    parser.add_argument('--filter_window', type=int, default=5,
                        help='Moving average filter window size')
    parser.add_argument('--test_ratio', type=float, default=0.2,
                        help='Fraction of data for testing')
    parser.add_argument('--tune', action='store_true',
                        help='Run hyperparameter tuning over n_states')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Resolve paths relative to project root
    data_dir = PROJECT_ROOT / args.data_dir
    output_dir = PROJECT_ROOT / args.output_dir
    model_dir = PROJECT_ROOT / args.model_dir
    
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("HMM ACTIVITY RECOGNITION PIPELINE")
    print("=" * 60)
    print(f"  Data directory:   {data_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Model directory:  {model_dir}")
    
    # ========================================================
    # STEP 1: Load Data
    # ========================================================
    print("\n[STEP 1] Loading data...")
    
    # Load only the labeled activity files (not Mix)
    activity_files = {}
    for f in data_dir.glob('*'):
        if not f.is_file():
            continue
        name_lower = f.stem.lower()
        if 'stand' in name_lower:
            activity_files['standing'] = f.name
        elif 'walk' in name_lower:
            activity_files['walking'] = f.name
        elif 'run' in name_lower:
            activity_files['running'] = f.name
    
    data = load_activity_data(str(data_dir), activity_files)
    print_data_summary(data)
    
    # Also load mix data if available for later testing
    mix_file = None
    for f in data_dir.glob('*'):
        if 'mix' in f.stem.lower():
            mix_file = f
            break
    
    # ========================================================
    # STEP 2: Preprocess
    # ========================================================
    print("\n[STEP 2] Preprocessing...")
    
    # Determine window size in samples based on sampling rate
    # Use the first activity's sampling rate as reference
    first_label = list(data.keys())[0]
    sampling_rate = compute_sampling_rate(data[first_label])
    window_samples = max(10, int(args.window_sec * sampling_rate))
    
    print(f"  Sampling rate:   ~{sampling_rate:.1f} Hz")
    print(f"  Window size:     {args.window_sec}s = {window_samples} samples")
    print(f"  Filter window:   {args.filter_window}")
    print(f"  Overlap:         {args.overlap * 100:.0f}%")
    
    # Extract, filter, augment, and window each activity
    raw_xyz = {}
    filtered_xyz = {}
    windows_by_class = {}
    
    for label, df in data.items():
        xyz = extract_xyz(df)
        raw_xyz[label] = xyz
        
        # Apply moving average filter
        filt = moving_average_filter(xyz, args.filter_window)
        filtered_xyz[label] = filt
        
        # Add magnitude feature (4D: x, y, z, mag)
        augmented = augment_with_magnitude(filt)
        
        # Segment into windows
        windows = segment_into_windows(augmented, window_samples, args.overlap)
        windows_by_class[label] = windows
        
        print(f"  {label}: {len(xyz)} samples -> {len(windows)} windows")
    
    # ========================================================
    # STEP 3: Visualization - Raw & Preprocessed Signals
    # ========================================================
    print("\n[STEP 3] Generating signal visualizations...")
    
    # Raw signals
    timestamps_dict = {label: extract_xyz(df)[:, 0] 
                       for label, df in data.items()}  # This is wrong, let's use proper timestamps
    timestamps_dict = {label: df['timestamp'].values 
                       for label, df in data.items()}
    
    plot_raw_signals(raw_xyz, timestamps_dict,
                     save_path=str(output_dir / 'raw_signals.png'))
    
    # Raw vs filtered comparison for each activity
    for label in raw_xyz:
        plot_preprocessed_comparison(
            raw_xyz[label], filtered_xyz[label],
            title=f'{label.capitalize()} - Raw vs Filtered (MA window={args.filter_window})',
            save_path=str(output_dir / f'filter_comparison_{label}.png')
        )
    
    # Magnitude distributions
    plot_magnitude_distributions(raw_xyz,
                                save_path=str(output_dir / 'magnitude_distributions.png'))
    
    # ========================================================
    # STEP 4: Train/Test Split
    # ========================================================
    print("\n[STEP 4] Splitting data...")
    
    train_dict, test_windows, test_labels = train_test_split_windows(
        windows_by_class, test_ratio=args.test_ratio, random_state=42
    )
    
    for label in train_dict:
        print(f"  {label}: {len(train_dict[label])} train, "
              f"{sum(1 for l in test_labels if l == label)} test")
    
    # Fit scaler on training data only
    all_train_windows = []
    for windows in train_dict.values():
        all_train_windows.extend(windows)
    
    scaler = fit_scaler(all_train_windows)
    
    # Normalize training and test data
    normalized_train = {}
    for label, windows in train_dict.items():
        normalized_train[label] = normalize_sequences(windows, scaler)
    
    normalized_test = normalize_sequences(test_windows, scaler)
    
    # ========================================================
    # STEP 5: Train Classifier
    # ========================================================
    print("\n[STEP 5] Training classifier...")
    
    classifier = ActivityHMMClassifier(
        n_hidden_states=args.n_states,
        n_iter=100,
        covariance_type='full',
        n_restarts=5,
        random_state=42
    )
    
    classifier.fit(normalized_train)
    
    # ========================================================
    # STEP 6: Evaluate
    # ========================================================
    print("\n[STEP 6] Evaluating on test set...")
    
    predictions = []
    all_scores = []
    
    for seq in normalized_test:
        pred, scores = classifier.predict_with_scores(seq)
        predictions.append(pred)
        all_scores.append(scores)
    
    activity_labels = sorted(train_dict.keys())
    results = evaluate_classifier(predictions, test_labels, activity_labels)
    print_evaluation_report(results)
    
    # ========================================================
    # STEP 7: Evaluation Visualizations
    # ========================================================
    print("\n[STEP 7] Generating evaluation visualizations...")
    
    plot_confusion_matrix(
        results['confusion_matrix'], results['labels'],
        save_path=str(output_dir / 'confusion_matrix.png')
    )
    
    plot_log_likelihood_scores(
        all_scores, test_labels,
        save_path=str(output_dir / 'log_likelihood_scores.png')
    )
    
    # ========================================================
    # STEP 8: Hyperparameter Tuning (Optional)
    # ========================================================
    if args.tune:
        print("\n[STEP 8] Hyperparameter tuning...")
        
        states_to_try = [2, 3, 4, 5, 6, 8]
        tuning_results = {}
        
        for n_states in states_to_try:
            print(f"\n  Testing n_states={n_states}...")
            
            clf = ActivityHMMClassifier(
                n_hidden_states=n_states,
                n_iter=100,
                covariance_type='full',
                n_restarts=3,
                random_state=42
            )
            clf.fit(normalized_train)
            
            preds = clf.predict_batch(normalized_test)
            res = evaluate_classifier(preds, test_labels, activity_labels)
            tuning_results[n_states] = res
            
            print(f"    Accuracy: {res['accuracy']:.4f}, "
                  f"F1: {res['f1_macro']:.4f}")
        
        plot_hyperparameter_search(
            tuning_results,
            save_path=str(output_dir / 'hyperparameter_tuning.png')
        )
        
        # Find best
        best_states = max(tuning_results, 
                         key=lambda k: tuning_results[k]['f1_macro'])
        print(f"\n  Best n_states: {best_states} "
              f"(F1={tuning_results[best_states]['f1_macro']:.4f})")
    
    # ========================================================
    # STEP 9: Save Model
    # ========================================================
    print("\n[STEP 9] Saving model...")
    classifier.save(str(model_dir))
    
    # Also save the scaler
    import joblib
    joblib.dump(scaler, model_dir / 'scaler.pkl')
    print(f"  Scaler saved to {model_dir / 'scaler.pkl'}")
    
    # ========================================================
    # STEP 10: Test on Mix Data (if available)
    # ========================================================
    if mix_file is not None:
        print(f"\n[STEP 10] Testing on mixed activity data ({mix_file.name})...")
        from src.data_loader import load_single_file
        
        mix_df = load_single_file(str(mix_file))
        mix_xyz = extract_xyz(mix_df)
        mix_filtered = moving_average_filter(mix_xyz, args.filter_window)
        mix_augmented = augment_with_magnitude(mix_filtered)
        
        # Segment into windows
        mix_windows = segment_into_windows(
            mix_augmented, window_samples, args.overlap
        )
        mix_normalized = normalize_sequences(mix_windows, scaler)
        
        print(f"  Mix data: {len(mix_xyz)} samples -> {len(mix_windows)} windows")
        
        # Predict each window
        mix_predictions = []
        for seq in mix_normalized:
            pred, scores = classifier.predict_with_scores(seq)
            mix_predictions.append(pred)
        
        # Print distribution of predictions
        from collections import Counter
        pred_counts = Counter(mix_predictions)
        print(f"\n  Predictions on mix data:")
        for label in activity_labels:
            count = pred_counts.get(label, 0)
            pct = count / len(mix_predictions) * 100 if mix_predictions else 0
            print(f"    {label}: {count} windows ({pct:.1f}%)")
        
        # Plot timeline of predictions
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 3))
        
        color_map = {'standing': '#3498db', 'walking': '#2ecc71', 'running': '#e74c3c'}
        colors = [color_map.get(p, 'gray') for p in mix_predictions]
        
        ax.bar(range(len(mix_predictions)), [1]*len(mix_predictions),
               color=colors, width=1.0, edgecolor='none')
        ax.set_xlim(0, len(mix_predictions))
        ax.set_xlabel('Window Index', fontsize=11)
        ax.set_title('Activity Predictions on Mixed Data', 
                     fontsize=13, fontweight='bold')
        ax.set_yticks([])
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=color_map[l], label=l.capitalize())
                          for l in activity_labels if l in color_map]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(str(output_dir / 'mix_predictions_timeline.png'), 
                    dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_dir / 'mix_predictions_timeline.png'}")
        plt.close()
    
    # ========================================================
    # DONE
    # ========================================================
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\n  Results saved to: {output_dir}")
    print(f"  Model saved to:   {model_dir}")
    print(f"  Final accuracy:   {results['accuracy'] * 100:.1f}%")
    print(f"  Final F1 (macro): {results['f1_macro'] * 100:.1f}%")
    print()


if __name__ == '__main__':
    main()
