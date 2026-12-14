"""
Download MovieLens 100K into data/ml-100k (non-interactive).

The pipeline also downloads it automatically on first use; this script makes
the step explicit (CI, offline preparation).

Usage:
    python scripts/download_data.py            # skip if already present
    python scripts/download_data.py --force    # download again
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.config import DATA_DIR, RATINGS_FILE  # noqa: E402
from pipeline.data_ingestion import download_dataset  # noqa: E402
from pipeline.exceptions import DataIngestionError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="Download even if present")
    args = parser.parse_args()

    if RATINGS_FILE.is_file() and not args.force:
        print(f"Dataset already present: {RATINGS_FILE}")
        return 0
    try:
        path = download_dataset(DATA_DIR)
    except DataIngestionError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"Dataset ready: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
