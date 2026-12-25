"""Paths and constants shared across the project."""
from pathlib import Path

SEED = 42

# ----- Paths (all relative to the repository root) -------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"               # one processed .pkl per KOI
KOI_CSV = DATA_DIR / "koi_cumulative.csv"    # cached NASA Exoplanet Archive table
DATASET_NPZ = DATA_DIR / "dataset.npz"       # all model inputs (build_dataset.py)
KEPT_CSV = DATA_DIR / "kept_koi.csv"         # KOI rows that made it into the dataset
FAILED_JSON = DATA_DIR / "failed.json"       # KOIs that errored during processing

ARTIFACT_DIR = ROOT / "artifacts"
FIGURE_DIR = ARTIFACT_DIR / "figures"
MODEL_WEIGHTS = ARTIFACT_DIR / "model.weights.h5"
HISTORY_CSV = ARTIFACT_DIR / "history.csv"
SPLIT_NPZ = ARTIFACT_DIR / "split.npz"
SCALER_PKL = ARTIFACT_DIR / "meta_scaler.pkl"
METRICS_JSON = ARTIFACT_DIR / "metrics.json"

# ----- NASA Exoplanet Archive (KOI cumulative table) -----------------------
TAP_COLUMNS = [
    "kepoi_name",
    "kepid",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_model_snr",
    "koi_srad",
    "koi_steff",
    "koi_slogg",
]
TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+"
    + ",".join(TAP_COLUMNS)
    + "+from+cumulative&format=csv"
)

# ----- Dataset -------------------------------------------------------------
SAMPLE_SIZE = 4000          # balanced: half positive, half negative
LOCAL_BINS = 201
GLOBAL_BINS = 2001
POSITIVE_DISPOSITIONS = ["CONFIRMED", "CANDIDATE"]   # label 1
NEGATIVE_DISPOSITIONS = ["FALSE POSITIVE"]           # label 0

# Catalog values used as inputs (columns 0-7 of the metadata vector);
# the 6 diagnostic features are appended after them (columns 8-13).
METADATA_COLS = [
    "koi_period",
    "koi_depth",
    "koi_duration",
    "koi_prad",
    "koi_model_snr",
    "koi_srad",
    "koi_steff",
    "koi_slogg",
]
N_DIAGNOSTIC = 6
N_META_FEATURES = len(METADATA_COLS) + N_DIAGNOSTIC   # 14

# Keras input layers are named "input_<name>"
INPUT_NAMES = ["local", "global", "oddeven", "sec", "centroid", "metadata"]
CLASS_NAMES = ["False Positive", "Confirmed/Candidate"]
