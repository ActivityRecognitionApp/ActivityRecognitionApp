"""
Evaluation Module
=================
Evaluation utilities for the HMM activity classifier including:
- Accuracy, precision, recall, F1-score
- Confusion matrix
- Classification report
- Hyperparameter tuning
"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix,
    f1_score
)


def evaluate_classifier(predictions: List[str], 
                        ground_truth: List[str],
                        labels: List[str] = None
                        ) -> Dict:
    """
    Compute evaluation metrics for the classifier.
    
    Args:
        predictions: List of predicted activity labels.
        ground_truth: List of true activity labels.
        labels: Ordered list of class labels (optional).
        
    Returns:
        Dictionary with accuracy, per-class metrics, confusion matrix, etc.
    """
    if labels is None:
        labels = sorted(set(ground_truth))
    
    acc = accuracy_score(ground_truth, predictions)
    f1_macro = f1_score(ground_truth, predictions, average='macro', 
                        labels=labels, zero_division=0)
    cm = confusion_matrix(ground_truth, predictions, labels=labels)
    report = classification_report(ground_truth, predictions, 
                                   labels=labels, zero_division=0,
                                   output_dict=True)
    
    results = {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'confusion_matrix': cm,
        'labels': labels,
        'classification_report': report,
        'predictions': predictions,
        'ground_truth': ground_truth
    }
    
    return results


def print_evaluation_report(results: Dict) -> None:
    """
    Print a formatted evaluation report.
    
    Args:
        results: Dictionary from evaluate_classifier().
    """
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\n  Overall Accuracy: {results['accuracy']:.4f} "
          f"({results['accuracy'] * 100:.1f}%)")
    print(f"  Macro F1-Score:   {results['f1_macro']:.4f}")
    
    # Per-class metrics
    report = results['classification_report']
    labels = results['labels']
    
    print(f"\n  {'Class':<12} {'Precision':>10} {'Recall':>10} "
          f"{'F1-Score':>10} {'Support':>10}")
    print("  " + "-" * 52)
    
    for label in labels:
        if label in report:
            r = report[label]
            print(f"  {label:<12} {r['precision']:>10.4f} {r['recall']:>10.4f} "
                  f"{r['f1-score']:>10.4f} {r['support']:>10.0f}")
    
    # Confusion matrix
    cm = results['confusion_matrix']
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>12}", end="")
    for label in labels:
        print(f" {label:>10}", end="")
    print()
    for i, label in enumerate(labels):
        print(f"  {label:>12}", end="")
        for j in range(len(labels)):
            print(f" {cm[i, j]:>10}", end="")
        print()
    
    print("\n" + "=" * 60)


def train_test_split_windows(windows_by_class: Dict[str, List[np.ndarray]],
                              test_ratio: float = 0.2,
                              random_state: int = 42
                              ) -> Tuple[Dict[str, List[np.ndarray]], 
                                         List[np.ndarray], 
                                         List[str]]:
    """
    Split windowed data into train and test sets, stratified by class.
    
    Args:
        windows_by_class: Dict mapping activity labels to lists of windows.
        test_ratio: Fraction of windows to use for testing.
        random_state: Random seed.
        
    Returns:
        Tuple of (train_dict, test_windows, test_labels).
    """
    rng = np.random.RandomState(random_state)
    
    train_dict = {}
    test_windows = []
    test_labels = []
    
    for label, windows in windows_by_class.items():
        n = len(windows)
        n_test = max(1, int(n * test_ratio))
        
        indices = rng.permutation(n)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        
        train_dict[label] = [windows[i] for i in train_idx]
        
        for i in test_idx:
            test_windows.append(windows[i])
            test_labels.append(label)
    
    return train_dict, test_windows, test_labels
