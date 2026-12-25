"""Step 2: train the multi-branch network on the dataset built by build_dataset.py.

Usage:
    python train.py
    python train.py --epochs 100 --batch-size 32
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import callbacks

from exovet.config import (
    ARTIFACT_DIR,
    HISTORY_CSV,
    MODEL_WEIGHTS,
    SCALER_PKL,
    SEED,
    SPLIT_NPZ,
)
from exovet.data import load_dataset, model_inputs
from exovet.model import build_exominer_style_network, compile_model
from exovet.splits import apply_scaler, fit_scaler, make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)

    data, _ = load_dataset()
    y = data["y"]
    groups = data["kepid"]

    # Time-series inputs must be 3D: (samples, bins, channels)
    data["loc"] = np.atleast_3d(data["loc"])
    data["glob"] = np.atleast_3d(data["glob"])

    # --- Split by star (about 64/16/20) ---
    tr_i, val_i, test_i = make_splits(y, groups)
    print(f"train {len(tr_i)} | validation {len(val_i)} | test {len(test_i)}")

    # --- Scale metadata using training rows only ---
    scaler = fit_scaler(data["meta_raw"], tr_i)
    meta = apply_scaler(scaler, data["meta_raw"])

    # --- Build & compile ---
    model = build_exominer_style_network(
        local_shape=(data["loc"].shape[1], data["loc"].shape[2]),
        global_shape=(data["glob"].shape[1], data["glob"].shape[2]),
        oddeven_shape=(201, 2),
        sec_shape=(201, 1),
        centroid_shape=(201, 1),
        meta_shape=(meta.shape[1],),
    )
    model.summary()
    compile_model(model)

    # --- Callbacks for stable training ---
    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
    )

    # --- Train ---
    fit_x = model_inputs(data, meta, tr_i)
    val_x = model_inputs(data, meta, val_i)
    history = model.fit(fit_x, y[tr_i], validation_data=(val_x, y[val_i]),
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=[early_stopping, reduce_lr])

    # --- Save everything evaluate.py needs ---
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_weights(MODEL_WEIGHTS)
    pd.DataFrame(history.history).to_csv(HISTORY_CSV, index=False)
    np.savez(SPLIT_NPZ, train=tr_i, val=val_i, test=test_i)
    with open(SCALER_PKL, "wb") as fh:
        pickle.dump(scaler, fh)
    print(f"Saved weights, history, split and scaler to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
