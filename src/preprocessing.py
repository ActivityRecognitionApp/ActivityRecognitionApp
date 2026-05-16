"""
Preprocessing Module
====================
Signal preprocessing for accelerometer data including:
- Moving average filter for noise reduction
- Normalization (StandardScaler)
- Magnitude computation
- Windowing with overlap for sequence segmentation
"""

import numpy as np
from typing import List, Tuple, Optional
from sklearn.preprocessing import StandardScaler


def moving_average_filter(data: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Apply a simple moving average filter to smooth high-frequency noise.
    
    Args:
        data: Input array of shape (n_samples, n_features).
        window_size: Number of samples to average over. Must be odd.
        
    Returns:
        Smoothed array of same shape.
    """
    if window_size < 1:
        return data
    if window_size % 2 == 0:
        window_size += 1  # Ensure odd window for symmetric filtering
    
    n_samples, n_features = data.shape
    filtered = np.zeros_like(data)
    
    # Use numpy convolution for efficiency
    kernel = np.ones(window_size) / window_size
    for col in range(n_features):
        filtered[:, col] = np.convolve(data[:, col], kernel, mode='same')
    
    return filtered


def compute_magnitude(data: np.ndarray) -> np.ndarray:
    """
    Compute the acceleration magnitude: sqrt(x^2 + y^2 + z^2).
    
    Args:
        data: Array of shape (n_samples, 3) with x, y, z columns.
        
    Returns:
        Array of shape (n_samples, 1) with magnitude values.
    """
    return np.sqrt(np.sum(data**2, axis=1, keepdims=True))


def augment_with_magnitude(data: np.ndarray) -> np.ndarray:
    """
    Append magnitude as a 4th feature column.
    
    Args:
        data: Array of shape (n_samples, 3) with x, y, z columns.
        
    Returns:
        Array of shape (n_samples, 4) with x, y, z, magnitude columns.
    """
    mag = compute_magnitude(data)
    return np.hstack([data, mag])


def segment_into_windows(data: np.ndarray, 
                         window_size: int, 
                         overlap: float = 0.5) -> List[np.ndarray]:
    """
    Segment continuous data into fixed-size overlapping windows.
    
    Args:
        data: Input array of shape (n_samples, n_features).
        window_size: Number of samples per window.
        overlap: Fraction of overlap between consecutive windows (0 to <1).
        
    Returns:
        List of numpy arrays, each of shape (window_size, n_features).
    """
    step_size = max(1, int(window_size * (1 - overlap)))
    windows = []
    
    for start in range(0, len(data) - window_size + 1, step_size):
        window = data[start:start + window_size]
        windows.append(window)
    
    return windows


def fit_scaler(sequences: List[np.ndarray]) -> StandardScaler:
    """
    Fit a StandardScaler on concatenated training sequences.
    
    Args:
        sequences: List of arrays, each of shape (n_samples, n_features).
        
    Returns:
        Fitted StandardScaler.
    """
    all_data = np.vstack(sequences)
    scaler = StandardScaler()
    scaler.fit(all_data)
    return scaler


def normalize_sequences(sequences: List[np.ndarray], 
                         scaler: StandardScaler) -> List[np.ndarray]:
    """
    Normalize each sequence using a pre-fitted scaler.
    
    Args:
        sequences: List of arrays to normalize.
        scaler: Pre-fitted StandardScaler.
        
    Returns:
        List of normalized arrays.
    """
    return [scaler.transform(seq) for seq in sequences]


def preprocess_pipeline(raw_data: np.ndarray,
                        filter_window: int = 5,
                        add_magnitude: bool = True,
                        window_size: Optional[int] = None,
                        overlap: float = 0.5,
                        scaler: Optional[StandardScaler] = None
                        ) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
    """
    Full preprocessing pipeline for a single activity recording.
    
    Steps:
        1. Moving average filter
        2. (Optional) Append magnitude feature
        3. (Optional) Segment into windows
    
    Note: Normalization is done separately to avoid data leakage
    (scaler should be fitted on training data only).
    
    Args:
        raw_data: Raw x,y,z array of shape (n_samples, 3).
        filter_window: Moving average window size.
        add_magnitude: Whether to add magnitude as 4th feature.
        window_size: If provided, segment into windows of this size.
        overlap: Window overlap fraction.
        scaler: If provided, normalize the data.
        
    Returns:
        Tuple of (processed_continuous_data, list_of_windows_or_None).
    """
    # Step 1: Smooth
    processed = moving_average_filter(raw_data, filter_window)
    
    # Step 2: Add magnitude
    if add_magnitude:
        processed = augment_with_magnitude(processed)
    
    # Step 3: Normalize if scaler provided
    if scaler is not None:
        processed = scaler.transform(processed)
    
    # Step 4: Segment into windows
    windows = None
    if window_size is not None:
        windows = segment_into_windows(processed, window_size, overlap)
    
    return processed, windows
