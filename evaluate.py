"""Step 3: evaluate the trained network on the held-out test stars.

Usage:
    python evaluate.py

Writes figures to artifacts/figures/ and metrics to artifacts/metrics.json.
"""
import pickle

import matplotlib

matplotlib.use("Agg")  # save figures to disk instead of opening windows

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from exovet.config import (  # noqa: E402
    FIGURE_DIR,
    HISTORY_CSV,
    METRICS_JSON,
    MODEL_WEIGHTS,
    SCALER_PKL,
    SPLIT_NPZ,
)
from exovet.data import load_dataset, model_inputs  # noqa: E402
from exovet.evaluation import run_evaluation  # noqa: E402
from exovet.model import build_exominer_style_network  # noqa: E402
from exovet.splits import apply_scaler  # noqa: E402


def main():
    for path in (MODEL_WEIGHTS, SPLIT_NPZ, SCALER_PKL):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python train.py` first.")

    data, kept = load_dataset()
    data["loc"] = np.atleast_3d(data["loc"])
    data["glob"] = np.atleast_3d(data["glob"])

    split = np.load(SPLIT_NPZ)
    tr_i, test_i = split["train"], split["test"]
    with open(SCALER_PKL, "rb") as fh:
        scaler = pickle.load(fh)
    meta = apply_scaler(scaler, data["meta_raw"])

    model = build_exominer_style_network(
        local_shape=(data["loc"].shape[1], data["loc"].shape[2]),
        global_shape=(data["glob"].shape[1], data["glob"].shape[2]),
        oddeven_shape=(201, 2),
        sec_shape=(201, 1),
        centroid_shape=(201, 1),
        meta_shape=(meta.shape[1],),
    )
    model.load_weights(MODEL_WEIGHTS)

    # --- Predict probabilities on the test stars ---
    probs = model.predict(model_inputs(data, meta, test_i)).ravel()

    history_df = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else None
    run_evaluation(data, kept, test_i, tr_i, meta, probs, history_df=history_df,
                   figure_dir=FIGURE_DIR, metrics_path=METRICS_JSON)


if __name__ == "__main__":
    main()
