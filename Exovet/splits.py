"""Star-grouped train / validation / test split and metadata scaling."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .config import SEED


def group_split(indices, y, groups, seed=SEED):
    """Hold out one stratified fold (~20%) with no star shared between the two parts."""
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    a, b = next(cv.split(indices, y[indices], groups[indices]))
    return indices[a], indices[b]


def make_splits(y, groups):
    """Split by star (about 64/16/20). Returns (train_idx, val_idx, test_idx)."""
    idx = np.arange(len(y))
    rest_i, test_i = group_split(idx, y, groups)
    tr_i, val_i = group_split(rest_i, y, groups)
    assert not set(groups[tr_i]) & set(groups[test_i])
    assert not set(groups[val_i]) & set(groups[test_i])
    assert not set(groups[tr_i]) & set(groups[val_i])
    return tr_i, val_i, test_i


def fit_scaler(meta_raw, train_idx):
    """Fit the metadata scaler on the training rows only."""
    return StandardScaler().fit(meta_raw[train_idx])


def apply_scaler(scaler, meta_raw):
    return np.nan_to_num(scaler.transform(meta_raw), nan=0.0, posinf=3.0, neginf=-3.0)
