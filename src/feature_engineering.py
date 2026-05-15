"""Feature preparation helpers."""

from __future__ import annotations

import pandas as pd

from .data_loader import FEATURE_COLUMNS


def split_modal_features_and_labels(df: pd.DataFrame):
    """Return modal-frequency feature matrix and binary damage labels."""
    missing = [col for col in FEATURE_COLUMNS + ["label_binary"] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df[FEATURE_COLUMNS].copy(), df["label_binary"].astype(int).copy()


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize class counts and percentages."""
    counts = df["label"].value_counts().rename_axis("label").reset_index(name="count")
    counts["percentage"] = counts["count"] / len(df)
    return counts

