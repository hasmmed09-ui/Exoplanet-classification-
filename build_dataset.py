"""Step 1: download the KOI table and Kepler light curves, and build the model inputs.

Usage:
    python build_dataset.py
    python build_dataset.py --cache-dir /path/to/cache      # e.g. a Google Drive folder on Colab
    python build_dataset.py --refresh-koi                   # re-download the KOI table

Light curves are downloaded from MAST one star at a time. The first run takes a long
time; each processed KOI is cached, so interrupted or repeated runs pick up where they left off.
"""
import argparse
import json
import socket
from pathlib import Path

from exovet.config import CACHE_DIR, DATASET_NPZ, FAILED_JSON, KEPT_CSV, SAMPLE_SIZE
from exovet.data import balance_and_fill, fetch_koi_table, prepare_koi_table, save_dataset
from exovet.pipeline import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE,
                        help="total KOIs to sample, half per class (default: %(default)s)")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR,
                        help="where per-KOI results are cached (default: %(default)s)")
    parser.add_argument("--refresh-koi", action="store_true",
                        help="re-download the KOI table instead of using the cached copy")
    args = parser.parse_args()

    socket.setdefaulttimeout(15.0)

    koi = fetch_koi_table(refresh=args.refresh_koi)
    print("KOI table loaded.")
    koi = prepare_koi_table(koi)
    print(f"Total targets available: {len(koi)}")

    balanced_koi = balance_and_fill(koi, total=args.sample_size)
    arrays, kept_df, failed = build_dataset(balanced_koi, cache_dir=args.cache_dir)

    save_dataset(arrays, kept_df)
    FAILED_JSON.parent.mkdir(parents=True, exist_ok=True)
    FAILED_JSON.write_text(json.dumps(failed, indent=2))
    print(f"Saved {DATASET_NPZ} and {KEPT_CSV}")


if __name__ == "__main__":
    main()
