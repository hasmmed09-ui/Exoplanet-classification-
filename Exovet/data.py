"""KOI table loading, class balancing, and saving / loading the built dataset."""
import io

import numpy as np
import pandas as pd
import requests

from .config import (
    DATASET_NPZ,
    INPUT_NAMES,
    KEPT_CSV,
    KOI_CSV,
    METADATA_COLS,
    NEGATIVE_DISPOSITIONS,
    POSITIVE_DISPOSITIONS,
    SAMPLE_SIZE,
    SEED,
    TAP_COLUMNS,
    TAP_URL,
)


def fetch_koi_table(path=KOI_CSV, refresh=False):
    """Fetch the KOI cumulative table from the NASA Exoplanet Archive.

    The table is cached at `path` so reruns use the same snapshot; pass
    refresh=True to download it again.
    """
    if path.exists() and not refresh:
        return pd.read_csv(path)
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(TAP_URL, headers=headers, timeout=120)
    if response.status_code != 200:
        raise RuntimeError(f"Failed to download metadata: {response.status_code}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(response.text, encoding="utf-8")
    return pd.read_csv(io.StringIO(response.text))


def prepare_koi_table(koi):
    """Keep Confirmed/Candidate (label 1) vs False Positive (label 0)."""
    missing = [c for c in TAP_COLUMNS if c not in koi.columns]
    if missing:
        raise ValueError(f"KOI table is missing columns: {missing}")
    koi = koi[koi["koi_disposition"].isin(POSITIVE_DISPOSITIONS + NEGATIVE_DISPOSITIONS)].copy()
    koi["label"] = koi["koi_disposition"].apply(lambda x: 1 if x in POSITIVE_DISPOSITIONS else 0)
    koi = koi.dropna(subset=['kepid', 'koi_period', 'koi_time0bk'])
    return koi


def balance_and_fill(koi, total=SAMPLE_SIZE, seed=SEED):
    """Sample `total // 2` KOIs per class, shuffle, and median-fill the catalog columns."""
    n_per_class = total // 2
    confirmed_df = koi[koi["label"] == 1]
    false_positive_df = koi[koi["label"] == 0]
    balanced = pd.concat([
        confirmed_df.sample(n=min(n_per_class, len(confirmed_df)), random_state=seed),
        false_positive_df.sample(n=min(n_per_class, len(false_positive_df)), random_state=seed),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)
    for col in METADATA_COLS:
        if col in balanced.columns:
            balanced[col] = balanced[col].fillna(balanced[col].median())
    return balanced


def save_dataset(arrays, kept_df, npz_path=DATASET_NPZ, csv_path=KEPT_CSV):
    """arrays: dict with keys loc, glob, oe, sec, cent, meta_raw, y, kepid."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    kept_df.to_csv(csv_path, index=False)


def load_dataset(npz_path=DATASET_NPZ, csv_path=KEPT_CSV):
    """Return (arrays dict, DataFrame of the KOI rows in the same order)."""
    if not npz_path.exists() or not csv_path.exists():
        raise FileNotFoundError(
            f"{npz_path} / {csv_path} not found. Run `python build_dataset.py` first."
        )
    with np.load(npz_path) as f:
        data = {k: f[k] for k in f.files}
    kept = pd.read_csv(csv_path)
    if len(kept) != len(data["y"]):
        raise ValueError("kept_koi.csv and dataset.npz are out of sync; rebuild the dataset.")
    return data, kept


def model_inputs(data, meta, idx):
    """Dict of model inputs for the rows in `idx` (`meta` = scaled metadata array)."""
    arrays = [data["loc"], data["glob"], data["oe"], data["sec"], data["cent"], meta]
    return {f"input_{n}": a[idx] for n, a in zip(INPUT_NAMES, arrays)}
