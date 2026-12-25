"""Download Kepler light curves and build the model inputs, one KOI at a time."""
import gc
import os
import pickle
import time

import lightkurve as lk
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import CACHE_DIR, METADATA_COLS
from .preprocessing import (
    detrend_median,
    diagnostic_features,
    extract_odd_even_views,
    extract_secondary_eclipse_view,
    process_centroid_views,
    process_global_view_2channel,
    process_local_view_2channel,
)


def process_star(row):
    """Return (local, global, odd/even, secondary, centroid, metadata) for one KOI, or None."""
    search = lk.search_lightcurve(f"KIC {int(row.kepid)}", mission="Kepler", author="Kepler",
                                  cadence="long")
    if len(search) < 5:
        return None
    coll = None
    for attempt in range(3):
        try:
            coll = search.download_all()
            break
        except Exception:
            time.sleep(2 ** attempt)
    if coll is None:
        raise RuntimeError("download failed")
    lc = coll.stitch().remove_nans()
    P, T0 = row['koi_period'], row['koi_time0bk']
    dur, dep = row['koi_duration'], row['koi_depth']
    lc = detrend_median(lc, dur)
    loc = process_local_view_2channel(lc, P, T0, dur)
    glob = process_global_view_2channel(lc, period=P, t0=T0, bins=2001)
    if loc is None or glob is None:
        return None
    t, f = lc.time.value, lc.flux.value
    oe = extract_odd_even_views(t, f, P, T0, dur, dep)
    sec = extract_secondary_eclipse_view(t, f, P, T0, dur, dep)
    cent = process_centroid_views(t, lc.centroid_col.value, lc.centroid_row.value, P, T0, dur)
    metadata = row[METADATA_COLS].values.astype(np.float32)
    meta = np.concatenate([metadata, diagnostic_features(lc, P, T0, dur, row['koi_srad'], row['koi_slogg'])])
    return (loc, glob, oe, sec, cent, meta)


def build_dataset(balanced_koi, cache_dir=CACHE_DIR):
    """Process every KOI in `balanced_koi`, caching each result as a pickle.

    Returns (arrays, kept_df, failed):
      arrays  - dict with loc, glob, oe, sec, cent, meta_raw, y, kepid
      kept_df - the KOI rows that produced a result, in the same order as the arrays
      failed  - {kepoi_name: error message} for KOIs that raised
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    loc_l, glob_l, oe_l, sec_l, cent_l, meta_l, y_l = [], [], [], [], [], [], []
    kept_rows, failed = [], {}
    print("Processing targets sequentially...")
    for _, row in tqdm(balanced_koi.iterrows(), total=len(balanced_koi)):
        ck = os.path.join(cache_dir, f"{row.kepoi_name}.pkl")
        try:
            if os.path.exists(ck):
                with open(ck, 'rb') as fh:
                    res = pickle.load(fh)
            else:
                res = process_star(row)
                with open(ck, 'wb') as fh:
                    pickle.dump(res, fh)
        except Exception as ex:
            failed[row.kepoi_name] = str(ex)[:120]
            continue
        if res is None:
            continue
        kept_rows.append(row)
        for lst, v in zip([loc_l, glob_l, oe_l, sec_l, cent_l, meta_l], res):
            lst.append(v)
        y_l.append(row['label'])
    gc.collect()

    if not kept_rows:
        raise RuntimeError(f"No KOIs could be processed ({len(failed)} errors). "
                           "Check your network connection and the errors in failed.json.")

    arrays = {
        "loc": np.array(loc_l, dtype=np.float32),
        "glob": np.array(glob_l, dtype=np.float32),
        "oe": np.array(oe_l, dtype=np.float32),
        "sec": np.array(sec_l, dtype=np.float32),
        "cent": np.array(cent_l, dtype=np.float32),
        "meta_raw": np.array(meta_l, dtype=np.float32),
        "y": np.array(y_l),
        "kepid": np.array([r['kepid'] for r in kept_rows]).astype(np.int64),
    }
    kept_df = pd.DataFrame(kept_rows).reset_index(drop=True)
    print(f"Dataset ready: {len(arrays['y'])} KOIs, {len(failed)} errors")
    print(arrays["loc"].shape, arrays["glob"].shape, arrays["meta_raw"].shape)
    return arrays, kept_df, failed
