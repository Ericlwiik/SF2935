"""Data loading utilities for Heart Failure dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, List
import pandas as pd

TARGET_CANDIDATES: List[str] = [
    "HeartDisease",
    "target",
]


def detect_target_column(df: pd.DataFrame) -> str:
    for c in TARGET_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"Could not detect target column among: {TARGET_CANDIDATES}")


def load_dataset(data_dir: str | Path) -> Tuple[pd.DataFrame, pd.Series]:
    data_dir = Path(data_dir)
    candidates = list(data_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV found in {data_dir}. Place dataset there.")
    # Pick the first CSV for now (assumption). Could be refined.
    df = pd.read_csv(candidates[0])
    target_col = detect_target_column(df)
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])
    return X, y
