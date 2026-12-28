"""Choose dashboard data explicitly so private files cannot be loaded by default."""

from pathlib import Path

import pandas as pd


def load_dataset(personal_path, demo_path, mode="demo"):
    if mode not in {"demo", "personal"}:
        raise ValueError("HUMANOS_DATA_MODE must be 'demo' or 'personal'.")
    path = Path(personal_path if mode == "personal" else demo_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset for {mode} mode was not found.")
    data = pd.read_csv(path)
    if "date" not in data.columns:
        raise ValueError("Dataset must contain a date column.")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if data.empty:
        raise ValueError("Dataset contains no valid dates.")
    return data, mode

