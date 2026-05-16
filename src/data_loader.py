"""
Data Loader Module
==================
Loads and parses accelerometer CSV data from the iOS Accelerometer app.
Handles semicolon-delimited files with timestamp;x;y;z format.
Sorts data by timestamp and validates structure.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def load_single_file(filepath: str) -> pd.DataFrame:
    """
    Load a single accelerometer CSV file.
    
    The iOS Accelerometer app exports data with semicolons as delimiters
    and columns: timestamp, x, y, z.
    
    Args:
        filepath: Path to the CSV file.
        
    Returns:
        DataFrame with columns [timestamp, x, y, z], sorted by timestamp.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    # Read with semicolon delimiter
    df = pd.read_csv(filepath, sep=';', dtype=float)
    
    # Validate expected columns
    expected_cols = {'timestamp', 'x', 'y', 'z'}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError(
            f"Expected columns {expected_cols}, got {set(df.columns)} in {filepath}"
        )
    
    # Sort by timestamp (data from the app can be out of order)
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Drop any rows with NaN values
    df = df.dropna()
    
    return df[['timestamp', 'x', 'y', 'z']]


def load_activity_data(data_dir: str, 
                       activity_files: Optional[Dict[str, str]] = None
                       ) -> Dict[str, pd.DataFrame]:
    """
    Load accelerometer data for each activity.
    
    Args:
        data_dir: Directory containing the data files.
        activity_files: Mapping of activity label -> filename. If None, uses
                       default mapping based on filename patterns.
    
    Returns:
        Dictionary mapping activity labels to DataFrames.
    """
    data_dir = Path(data_dir)
    
    if activity_files is None:
        # Auto-detect activity files based on common naming patterns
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
            elif 'mix' in name_lower:
                activity_files['mix'] = f.name
    
    data = {}
    for label, filename in activity_files.items():
        filepath = data_dir / filename
        print(f"Loading {label} data from {filepath.name}...")
        df = load_single_file(filepath)
        data[label] = df
        print(f"  -> {len(df)} samples, "
              f"duration: {df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]:.1f}s")
    
    return data


def extract_xyz(df: pd.DataFrame) -> np.ndarray:
    """
    Extract x, y, z columns as a numpy array.
    
    Args:
        df: DataFrame with x, y, z columns.
        
    Returns:
        numpy array of shape (n_samples, 3).
    """
    return df[['x', 'y', 'z']].values


def compute_sampling_rate(df: pd.DataFrame) -> float:
    """
    Estimate the sampling rate from timestamp differences.
    
    Args:
        df: DataFrame with a timestamp column, sorted by timestamp.
        
    Returns:
        Estimated sampling rate in Hz.
    """
    dt = np.diff(df['timestamp'].values)
    dt = dt[dt > 0]  # Filter out zero or negative diffs
    median_dt = np.median(dt)
    return 1.0 / median_dt if median_dt > 0 else 0.0


def print_data_summary(data: Dict[str, pd.DataFrame]) -> None:
    """Print a summary of loaded data."""
    print("\n" + "=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    for label, df in data.items():
        xyz = extract_xyz(df)
        sr = compute_sampling_rate(df)
        magnitude = np.sqrt(np.sum(xyz**2, axis=1))
        duration = df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]
        print(f"\n  {label.upper()}")
        print(f"    Samples:       {len(df)}")
        print(f"    Duration:      {duration:.1f}s")
        print(f"    Sampling rate: {sr:.1f} Hz")
        print(f"    Magnitude:     mean={magnitude.mean():.3f}, "
              f"std={magnitude.std():.3f}")
        print(f"    X range:       [{xyz[:, 0].min():.3f}, {xyz[:, 0].max():.3f}]")
        print(f"    Y range:       [{xyz[:, 1].min():.3f}, {xyz[:, 1].max():.3f}]")
        print(f"    Z range:       [{xyz[:, 2].min():.3f}, {xyz[:, 2].max():.3f}]")
    print("=" * 60)
