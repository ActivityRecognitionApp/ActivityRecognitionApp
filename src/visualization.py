"""
Visualization Module
====================
Plotting utilities for accelerometer data analysis and model evaluation:
- Raw signal plots
- Preprocessed vs raw comparison
- Confusion matrix heatmap
- Log-likelihood score comparison
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
from pathlib import Path


# Use a clean style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_raw_signals(data_dict: Dict[str, np.ndarray],
                     timestamps_dict: Dict[str, np.ndarray] = None,
                     save_path: Optional[str] = None,
                     max_samples: int = 500) -> None:
    """
    Plot raw accelerometer signals for each activity.
    
    Args:
        data_dict: Dict mapping activity labels to xyz arrays.
        timestamps_dict: Dict mapping labels to timestamp arrays (optional).
        save_path: Path to save the figure (optional).
        max_samples: Max number of samples to display per activity.
    """
    n_activities = len(data_dict)
    fig, axes = plt.subplots(n_activities, 1, figsize=(14, 4 * n_activities),
                              sharex=False)
    if n_activities == 1:
        axes = [axes]
    
    colors = ['#e74c3c', '#2ecc71', '#3498db']
    axis_labels = ['X', 'Y', 'Z']
    
    for ax, (label, data) in zip(axes, data_dict.items()):
        n = min(len(data), max_samples)
        if timestamps_dict and label in timestamps_dict:
            t = timestamps_dict[label][:n]
        else:
            t = np.arange(n)
        
        for col, color, axis_name in zip(range(3), colors, axis_labels):
            ax.plot(t, data[:n, col], color=color, alpha=0.8, 
                    linewidth=0.8, label=axis_name)
        
        ax.set_title(f'{label.upper()} - Raw Accelerometer Signal', 
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('Acceleration (g)', fontsize=11)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Time (s)', fontsize=11)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()


def plot_preprocessed_comparison(raw: np.ndarray,
                                  filtered: np.ndarray,
                                  title: str = "Raw vs Filtered",
                                  save_path: Optional[str] = None,
                                  max_samples: int = 300) -> None:
    """
    Compare raw and preprocessed signals side by side.
    
    Args:
        raw: Raw xyz data.
        filtered: Filtered xyz data.
        title: Plot title.
        save_path: Path to save the figure.
        max_samples: Max samples to show.
    """
    n = min(len(raw), max_samples)
    t = np.arange(n)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    axis_labels = ['X', 'Y', 'Z']
    
    for i, (ax, axis_name) in enumerate(zip(axes, axis_labels)):
        ax.plot(t, raw[:n, i], alpha=0.4, color='gray', 
                linewidth=0.6, label='Raw')
        ax.plot(t, filtered[:n, i], color='#e74c3c', 
                linewidth=1.2, label='Filtered')
        ax.set_ylabel(f'{axis_name} (g)', fontsize=11)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
    
    axes[0].set_title(title, fontsize=13, fontweight='bold')
    axes[-1].set_xlabel('Sample Index', fontsize=11)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray,
                          labels: List[str],
                          save_path: Optional[str] = None) -> None:
    """
    Plot a confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix array.
        labels: List of class labels.
        save_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'},
                ax=ax, linewidths=0.5, linecolor='white')
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()


def plot_log_likelihood_scores(scores_list: List[Dict[str, float]],
                                true_labels: List[str],
                                save_path: Optional[str] = None) -> None:
    """
    Plot log-likelihood scores for each test sequence.
    
    Args:
        scores_list: List of score dicts from score_all().
        true_labels: Corresponding true labels.
        save_path: Path to save the figure.
    """
    if not scores_list:
        return
    
    labels = sorted(scores_list[0].keys())
    n_sequences = len(scores_list)
    
    fig, ax = plt.subplots(figsize=(max(12, n_sequences * 0.3), 6))
    
    x = np.arange(n_sequences)
    width = 0.25
    colors = {'standing': '#3498db', 'walking': '#2ecc71', 'running': '#e74c3c'}
    
    for i, label in enumerate(labels):
        scores = [s.get(label, -np.inf) for s in scores_list]
        # Clip very negative values for display
        scores = [max(s, -1e6) for s in scores]
        color = colors.get(label, f'C{i}')
        ax.bar(x + i * width, scores, width, label=f'{label} model', 
               color=color, alpha=0.7)
    
    # Mark true labels on x-axis
    ax.set_xticks(x + width)
    tick_labels = [f"{tl}" for tl in true_labels]
    ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
    
    ax.set_xlabel('Test Sequence (true label)', fontsize=11)
    ax.set_ylabel('Log-Likelihood Score', fontsize=11)
    ax.set_title('Model Scores per Test Sequence', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()


def plot_magnitude_distributions(data_dict: Dict[str, np.ndarray],
                                  save_path: Optional[str] = None) -> None:
    """
    Plot acceleration magnitude distributions for each activity.
    
    Args:
        data_dict: Dict mapping activity labels to xyz arrays.
        save_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'standing': '#3498db', 'walking': '#2ecc71', 'running': '#e74c3c'}
    
    for label, data in data_dict.items():
        magnitude = np.sqrt(np.sum(data**2, axis=1))
        color = colors.get(label, None)
        ax.hist(magnitude, bins=50, alpha=0.5, label=label.capitalize(),
                color=color, density=True, edgecolor='white', linewidth=0.5)
    
    ax.set_xlabel('Acceleration Magnitude (g)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Acceleration Magnitude Distribution by Activity',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()


def plot_hyperparameter_search(results: Dict[int, Dict],
                                save_path: Optional[str] = None) -> None:
    """
    Plot accuracy vs number of hidden states.
    
    Args:
        results: Dict mapping n_states -> evaluation results dict.
        save_path: Path to save the figure.
    """
    states = sorted(results.keys())
    accuracies = [results[s]['accuracy'] for s in states]
    f1_scores = [results[s]['f1_macro'] for s in states]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(states, accuracies, 'o-', color='#3498db', linewidth=2,
            markersize=8, label='Accuracy')
    ax.plot(states, f1_scores, 's--', color='#e74c3c', linewidth=2,
            markersize=8, label='Macro F1')
    
    ax.set_xlabel('Number of Hidden States', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Hyperparameter Tuning: Hidden States',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_xticks(states)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()
