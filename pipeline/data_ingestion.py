"""
Data Ingestion Stage for ML Pipeline.

This module handles:
- Loading the raw ratings from local files (no interactive prompt, so it
  works in Docker, Airflow and CI)
- Downloading MovieLens 100K once when the local copy is missing
- Appending new ratings dropped into ``data/new_ratings/`` (weekly retraining
  "with new data")
- Fingerprinting the data (SHA-256) for reproducibility
- Building the Surprise dataset and splitting it into train/test sets

Changes compared to the starter:
    ``Dataset.load_builtin()`` asks "Dataset ml-100k could not be found. Do you
    want to download it? [Y/n]" on stdin. In a container or an Airflow task
    nobody can answer, so the task hangs or crashes. The data is now read from
    a local file that the pipeline downloads itself when needed.
"""

import io
import logging
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split

from pipeline.config import (
    ALLOW_DOWNLOAD,
    DATA_DIR,
    DATASET_NAME,
    DATASET_URL,
    NEW_DATA_DIR,
    RANDOM_STATE,
    RATING_SCALE,
    RATINGS_FILE,
    TEST_SIZE,
)
from pipeline.exceptions import DataIngestionError
from pipeline.utils import file_sha256, to_serializable

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RATING_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]
NEW_DATA_PATTERNS = ("*.csv", "*.tsv", "*.data")


# =============================================================================
# Raw data
# =============================================================================
def _ssl_contexts() -> List[Tuple[str, ssl.SSLContext]]:
    """
    Certificate stores to try for HTTPS downloads, in order.

    1. The system store (Python's default).
    2. Mozilla's CA bundle from ``certifi`` (installed with mlflow/requests).

    Some machines do not trust the certificate chain of files.grouplens.org
    with their system store (seen on the GitHub Actions Ubuntu runner and on
    Windows: "unable to get local issuer certificate"), while certifi's
    up-to-date bundle does. Certificate verification is never disabled.
    """
    contexts = [("system", ssl.create_default_context())]
    try:
        import certifi

        contexts.append(("certifi", ssl.create_default_context(cafile=certifi.where())))
    except ImportError:  # pragma: no cover - certifi comes with mlflow
        pass
    return contexts


def _download(url: str, timeout: float = 60) -> bytes:
    """
    Download ``url`` and return its content.

    Tries each certificate store of :func:`_ssl_contexts` in turn, but only
    moves on after a certificate verification error; any other network error
    is raised immediately.

    Raises:
        urllib.error.URLError: Network error, or no store trusts the server
    """
    last_error: Optional[Exception] = None
    for name, context in _ssl_contexts():
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=context) as response:
                return response.read()
        except urllib.error.URLError as e:
            if not isinstance(e.reason, ssl.SSLCertVerificationError):
                raise
            logger.warning("Certificate not trusted with the %s store (%s); trying the next one",
                           name, e.reason)
            last_error = e
    raise last_error


def download_dataset(dest_dir: Path = DATA_DIR, url: str = DATASET_URL) -> Path:
    """
    Download and extract MovieLens 100K into ``dest_dir``.

    Args:
        dest_dir: Folder that will contain ``ml-100k/``
        url: Dataset zip URL

    Returns:
        Path of the extracted ``u.data`` file

    Raises:
        DataIngestionError: Network error, untrusted certificate or invalid archive
    """
    logger.info("Downloading dataset from %s", url)
    try:
        payload = _download(url)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(dest_dir)
    except (OSError, zipfile.BadZipFile) as e:
        raise DataIngestionError(
            f"Could not download the dataset from {url}: {e}. "
            f"Download it manually and extract it into {dest_dir}."
        ) from e

    ratings_file = Path(dest_dir) / "ml-100k" / "u.data"
    if not ratings_file.is_file():
        raise DataIngestionError(f"Archive did not contain {ratings_file}")
    logger.info("Dataset extracted to %s", ratings_file.parent)
    return ratings_file


def _read_main_ratings(path: Path) -> pd.DataFrame:
    """Read the MovieLens ``u.data`` file (tab separated, no header)."""
    return pd.read_csv(
        path,
        sep="\t",
        names=RATING_COLUMNS,
        dtype={"user_id": str, "item_id": str},
    )


def _read_new_ratings(path: Path) -> pd.DataFrame:
    """
    Read a file of new ratings.

    Accepted format: CSV/TSV **with a header** containing at least
    ``user_id, item_id, rating`` (``timestamp`` optional).
    """
    sep = "\t" if path.suffix in (".tsv", ".data") else ","
    df = pd.read_csv(path, sep=sep, dtype={"user_id": str, "item_id": str})
    if "timestamp" not in df.columns:
        df["timestamp"] = 0
    return df


def find_new_data_files(new_data_dir: Path = NEW_DATA_DIR) -> List[Path]:
    """Return the new-ratings files in ``new_data_dir`` (sorted, deterministic)."""
    if not Path(new_data_dir).is_dir():
        return []
    files = {p for pattern in NEW_DATA_PATTERNS for p in Path(new_data_dir).glob(pattern)}
    return sorted(files)


def load_ratings(
    ratings_file: Path = RATINGS_FILE,
    new_data_dir: Optional[Path] = NEW_DATA_DIR,
    allow_download: bool = ALLOW_DOWNLOAD,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load all raw ratings into a DataFrame.

    Args:
        ratings_file: Main ratings file (MovieLens ``u.data`` format)
        new_data_dir: Optional folder with additional ratings files
        allow_download: Download MovieLens 100K if ``ratings_file`` is missing

    Returns:
        Tuple of (ratings DataFrame, metadata). The metadata contains the list
        of source files and their SHA-256 fingerprint (``data_hash``).

    Raises:
        DataIngestionError: File missing (and download disabled) or unreadable
    """
    ratings_file = Path(ratings_file)
    if not ratings_file.is_file():
        if not allow_download:
            raise DataIngestionError(
                f"Ratings file not found: {ratings_file}. "
                "Run `python scripts/download_data.py` or set ALLOW_DOWNLOAD=true."
            )
        ratings_file = download_dataset(ratings_file.parent.parent)

    sources = [ratings_file]
    try:
        frames = [_read_main_ratings(ratings_file)]
        for path in find_new_data_files(new_data_dir) if new_data_dir else []:
            logger.info("Appending new ratings from %s", path)
            frames.append(_read_new_ratings(path))
            sources.append(path)
        df = pd.concat(frames, ignore_index=True)
    except (OSError, ValueError, pd.errors.ParserError) as e:
        raise DataIngestionError(f"Could not read ratings data: {e}") from e

    metadata = {
        "sources": [str(p) for p in sources],
        "n_source_files": len(sources),
        "n_new_data_files": len(sources) - 1,
        "data_hash": file_sha256(sources),
        "n_raw_rows": len(df),
    }
    logger.info(
        "Loaded %d raw ratings from %d file(s), data_hash=%s",
        len(df), len(sources), metadata["data_hash"][:12],
    )
    return df, metadata


def build_dataset(df: pd.DataFrame, rating_scale: Tuple[float, float] = RATING_SCALE) -> Any:
    """
    Build a Surprise ``Dataset`` from a ratings DataFrame.

    IDs are kept as strings, exactly like ``Dataset.load_builtin('ml-100k')``
    and the Lab 1 API, so models trained here can be served by Lab 1.
    """
    reader = Reader(rating_scale=rating_scale)
    return Dataset.load_from_df(df[["user_id", "item_id", "rating"]], reader)


# =============================================================================
# Starter API (kept compatible)
# =============================================================================
def load_data(dataset_name: str = DATASET_NAME) -> Any:
    """
    Load the dataset as a Surprise Dataset object.

    Args:
        dataset_name: Name of the dataset to load (default: 'ml-100k')

    Returns:
        Surprise Dataset object

    Supported datasets:
        - 'ml-100k': read from the local file (downloaded once if missing)
        - other Surprise built-ins ('ml-1m', 'jester'): downloaded by Surprise
          without the interactive prompt

    Raises:
        DataIngestionError: The dataset could not be loaded
    """
    logger.info(f"Loading dataset: {dataset_name}")

    try:
        if dataset_name == DATASET_NAME:
            df, _ = load_ratings()
            data = build_dataset(df)
        else:
            data = Dataset.load_builtin(dataset_name, prompt=False)
        logger.info(f"Dataset '{dataset_name}' loaded successfully")
        return data
    except DataIngestionError:
        raise
    except Exception as e:
        logger.error(f"Failed to load dataset '{dataset_name}': {e}")
        raise DataIngestionError(f"Failed to load dataset '{dataset_name}': {e}") from e


def split_data(
    data: Any,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> Tuple[Any, Any]:
    """
    Split data into training and test sets.

    The split is deterministic for a given ``random_state`` and data order,
    so every experiment is evaluated on exactly the same test set.

    Args:
        data: Surprise Dataset object
        test_size: Proportion of data for testing (default: 0.2)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (trainset, testset)

    Raises:
        ValueError: ``test_size`` is not in (0, 1)
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    logger.info(f"Splitting data with test_size={test_size}, random_state={random_state}")

    trainset, testset = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state
    )

    logger.info(f"Training set size: {trainset.n_ratings} ratings")
    logger.info(f"Test set size: {len(testset)} ratings")

    return trainset, testset


def trainset_to_dataset(trainset: Any, rating_scale: Tuple[float, float] = RATING_SCALE) -> Any:
    """
    Turn a Surprise ``Trainset`` back into a ``Dataset`` (raw ids kept).

    Used for cross-validation during model selection: the folds are built
    from the training split only, so the hold-out test set is never seen
    while comparing configurations and stays an unbiased final check.
    (Splitting the *full* dataset with the same seed would make one CV fold
    identical to the hold-out test set.)

    Args:
        trainset: Surprise Trainset (e.g. from :func:`split_data`)
        rating_scale: Rating scale of the data

    Returns:
        Surprise Dataset containing exactly the training ratings
    """
    df = pd.DataFrame(
        [(trainset.to_raw_uid(u), trainset.to_raw_iid(i), r)
         for u, i, r in trainset.all_ratings()],
        columns=["user_id", "item_id", "rating"],
    )
    return build_dataset(df, rating_scale)


def get_data_stats(data: Any) -> dict:
    """
    Get basic statistics about the dataset.

    Args:
        data: Surprise Dataset object

    Returns:
        Dictionary with dataset statistics (JSON serializable)
    """
    # Build full trainset to get statistics
    trainset = data.build_full_trainset()

    stats = {
        "n_users": trainset.n_users,
        "n_items": trainset.n_items,
        "n_ratings": trainset.n_ratings,
        "rating_scale": (trainset.rating_scale[0], trainset.rating_scale[1]),
        "global_mean": trainset.global_mean,
    }

    logger.info(f"Dataset statistics: {stats}")
    return to_serializable(stats)


def load_and_split(
    dataset_name: str = DATASET_NAME,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> Tuple[Any, Any, dict]:
    """
    Convenience function: ingest -> validate -> clean -> split, in one call.

    Args:
        dataset_name: Name of the dataset to load
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (trainset, testset, stats). ``stats`` also contains the data
        fingerprint (``data_hash``) and the data validation summary.

    Raises:
        DataIngestionError: Data could not be loaded
        DataValidationError: Data failed the validation checks
    """
    # Imported here to avoid a circular import (both modules use this one)
    from pipeline.preprocessing import clean_ratings
    from pipeline.validation import ensure_valid, validate_ratings

    if dataset_name != DATASET_NAME:
        data = load_data(dataset_name)
        stats = get_data_stats(data)
    else:
        df, metadata = load_ratings()
        ensure_valid(validate_ratings(df))
        df, _ = clean_ratings(df)
        data = build_dataset(df)
        stats = get_data_stats(data)
        stats.update(
            data_hash=metadata["data_hash"],
            n_source_files=metadata["n_source_files"],
            n_new_data_files=metadata["n_new_data_files"],
        )

    trainset, testset = split_data(data, test_size, random_state)
    stats.update(test_size=test_size, random_state=random_state,
                 n_train=trainset.n_ratings, n_test=len(testset))

    return trainset, testset, stats


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    # Test the data ingestion module
    print("Testing Data Ingestion Module")
    print("=" * 50)

    trainset, testset, stats = load_and_split()

    print("\nDataset Statistics:")
    print(f"  - Users: {stats['n_users']}")
    print(f"  - Items: {stats['n_items']}")
    print(f"  - Ratings: {stats['n_ratings']}")
    print(f"  - Rating scale: {stats['rating_scale']}")
    print(f"  - Global mean: {stats['global_mean']:.2f}")
    print(f"  - Data hash: {stats['data_hash'][:16]}...")

    print("\nData split:")
    print(f"  - Training: {trainset.n_ratings} ratings")
    print(f"  - Test: {len(testset)} ratings")
