"""
Utility functions for HR Attrition Analysis.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable

import matplotlib
# Use a non-interactive backend so plotting works in headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set visualization style once.
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def configure_console() -> None:
    """Configure console streams for safer Unicode output on Windows terminals."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def ensure_directories(*directories: str) -> None:
    """Create directories if they do not exist."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def load_data(filepath: str) -> pd.DataFrame:
    """Load HR dataset from CSV."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath)
    print(f"[OK] Data loaded successfully. Shape: {df.shape}")
    return df


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def get_numerical_columns(df: pd.DataFrame) -> list[str]:
    """Return numerical column names."""
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Return categorical column names."""
    return df.select_dtypes(include=["object"]).columns.tolist()


def save_figure(filename: str, dpi: int = 300) -> None:
    """Save the current matplotlib figure into the reports directory."""
    ensure_directories("reports")
    output_path = os.path.join("reports", filename)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"[OK] Figure saved: {output_path}")


# Configure at import so scripts that print Unicode markers do not crash.
configure_console()
