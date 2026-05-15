"""Data loading utilities for the bridge modal frequency dataset."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.io import loadmat


FEATURE_COLUMNS = [
    "mode_1_freq",
    "mode_2_freq",
    "mode_3_freq",
    "mode_4_freq",
]


def _find_member(names: Iterable[str], expected_suffix: str) -> str:
    """Find a zip member by suffix, allowing parent folders in the archive."""
    matches = [name for name in names if name.replace("\\", "/").endswith(expected_suffix)]
    if not matches:
        raise FileNotFoundError(f"Could not find {expected_suffix} inside the archive.")
    return matches[0]


def load_freq_fdd_from_nested_zip(raw_zip_path: Path) -> np.ndarray:
    """Load the freq_fdd variable from the nested bridge SHM zip archive.

    The expected archive layout is:
    2xnn95rpb5-1.zip -> SHM_Bridge_Modal.zip -> Yonghe_Modal_FDD.mat
    """
    raw_zip_path = Path(raw_zip_path)
    if not raw_zip_path.exists():
        raise FileNotFoundError(
            "Raw dataset zip not found. Place 2xnn95rpb5-1.zip into data/raw/ "
            "and run python main.py again."
        )

    with zipfile.ZipFile(raw_zip_path, "r") as outer_zip:
        nested_zip_name = _find_member(outer_zip.namelist(), "SHM_Bridge_Modal.zip")
        nested_zip_bytes = outer_zip.read(nested_zip_name)

    with zipfile.ZipFile(io.BytesIO(nested_zip_bytes), "r") as nested_zip:
        mat_name = _find_member(nested_zip.namelist(), "Yonghe_Modal_FDD.mat")
        mat_bytes = nested_zip.read(mat_name)

    mat_data = loadmat(io.BytesIO(mat_bytes))
    if "freq_fdd" not in mat_data:
        raise KeyError("Variable 'freq_fdd' was not found in Yonghe_Modal_FDD.mat.")

    freq = np.asarray(mat_data["freq_fdd"], dtype=float).squeeze()
    if freq.shape == (4, 216):
        return freq.T
    if freq.shape == (216, 4):
        return freq
    if 4 in freq.shape:
        axis = list(freq.shape).index(4)
        return np.moveaxis(freq, axis, -1).reshape(-1, 4)
    raise ValueError(f"Expected freq_fdd shape (4, 216) or (216, 4), got {freq.shape}.")


def build_modal_dataframe(freq_data: np.ndarray) -> pd.DataFrame:
    """Convert modal frequency data into a labeled dataframe."""
    if freq_data.shape[1] != 4:
        raise ValueError(f"Expected 4 modal features, got array with shape {freq_data.shape}.")

    df = pd.DataFrame(freq_data, columns=FEATURE_COLUMNS)
    normal_count = min(192, len(df))
    labels = ["undamaged"] * normal_count + ["damaged"] * (len(df) - normal_count)
    df["label"] = labels
    df["label_binary"] = (df["label"] == "damaged").astype(int)
    return df


def load_and_process_dataset(raw_zip_path: Path, processed_csv_path: Path) -> pd.DataFrame:
    """Load the raw nested zip dataset and save the processed CSV."""
    freq_data = load_freq_fdd_from_nested_zip(raw_zip_path)
    df = build_modal_dataframe(freq_data)
    processed_csv_path = Path(processed_csv_path)
    processed_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_csv_path, index=False)
    return df

