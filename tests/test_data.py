"""Tests for data ingestion, validation and preprocessing (synthetic data)."""

import ssl
import urllib.error
from unittest.mock import MagicMock

import pandas as pd
import pytest

from pipeline import data_ingestion
from pipeline.data_ingestion import (
    build_dataset,
    find_new_data_files,
    load_ratings,
    split_data,
    trainset_to_dataset,
)
from pipeline.exceptions import DataIngestionError, DataValidationError
from pipeline.preprocessing import clean_ratings, get_interaction_matrix_stats, preprocess_data
from pipeline.utils import file_sha256, flatten_params, to_serializable
from pipeline.validation import ensure_valid, validate_ratings


def _write_u_data(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", header=False, index=False)
    return path


class TestIngestion:
    def test_load_ratings_from_local_file(self, ratings_df, tmp_path):
        path = _write_u_data(ratings_df, tmp_path / "ml-100k" / "u.data")

        df, meta = load_ratings(path, new_data_dir=None, allow_download=False)

        assert len(df) == len(ratings_df)
        assert list(df.columns) == ["user_id", "item_id", "rating", "timestamp"]
        assert df["user_id"].dtype == object  # IDs stay strings (Lab 1 API format)
        assert meta["n_source_files"] == 1
        assert len(meta["data_hash"]) == 64

    def test_new_ratings_are_appended(self, ratings_df, tmp_path):
        path = _write_u_data(ratings_df, tmp_path / "ml-100k" / "u.data")
        new_dir = tmp_path / "new_ratings"
        new_dir.mkdir()
        pd.DataFrame({"user_id": ["999"], "item_id": ["1"], "rating": [5]}).to_csv(
            new_dir / "week_01.csv", index=False)

        df, meta = load_ratings(path, new_data_dir=new_dir, allow_download=False)

        assert len(df) == len(ratings_df) + 1
        assert meta["n_new_data_files"] == 1
        assert find_new_data_files(new_dir) == [new_dir / "week_01.csv"]

    def test_data_hash_changes_with_new_data(self, ratings_df, tmp_path):
        path = _write_u_data(ratings_df, tmp_path / "u.data")
        _, meta1 = load_ratings(path, new_data_dir=None, allow_download=False)
        _write_u_data(ratings_df.iloc[:-1], path)
        _, meta2 = load_ratings(path, new_data_dir=None, allow_download=False)
        assert meta1["data_hash"] != meta2["data_hash"]

    def test_missing_file_without_download_raises(self, tmp_path):
        with pytest.raises(DataIngestionError, match="not found"):
            load_ratings(tmp_path / "missing.data", new_data_dir=None, allow_download=False)

    @staticmethod
    def _fake_urlopen(outcomes, calls):
        """urlopen stub: one outcome per call (an exception to raise or bytes to return)."""
        def fake(url, timeout, context):
            calls.append(context)
            outcome = outcomes[len(calls) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            response = MagicMock()
            response.__enter__.return_value.read.return_value = outcome
            return response
        return fake

    def test_download_falls_back_to_certifi_on_certificate_error(self, monkeypatch):
        cert_error = urllib.error.URLError(ssl.SSLCertVerificationError("unable to get issuer"))
        calls = []
        monkeypatch.setattr(data_ingestion.urllib.request, "urlopen",
                            self._fake_urlopen([cert_error, b"zip-bytes"], calls))

        assert data_ingestion._download("https://example.org/x.zip") == b"zip-bytes"
        assert len(calls) == 2  # system store first, then certifi
        assert all(c.verify_mode == ssl.CERT_REQUIRED for c in calls)  # never disabled

    def test_download_does_not_retry_other_network_errors(self, monkeypatch):
        calls = []
        monkeypatch.setattr(data_ingestion.urllib.request, "urlopen",
                            self._fake_urlopen([urllib.error.URLError("timed out")], calls))
        with pytest.raises(urllib.error.URLError, match="timed out"):
            data_ingestion._download("https://example.org/x.zip")
        assert len(calls) == 1

    def test_download_error_when_no_store_trusts_the_server(self, monkeypatch, tmp_path):
        cert_error = urllib.error.URLError(ssl.SSLCertVerificationError("untrusted"))
        monkeypatch.setattr(data_ingestion.urllib.request, "urlopen",
                            self._fake_urlopen([cert_error, cert_error], []))
        with pytest.raises(DataIngestionError, match="Could not download"):
            data_ingestion.download_dataset(tmp_path, url="https://example.org/x.zip")

    def test_split_is_reproducible(self, ratings_df):
        data = build_dataset(ratings_df)
        _, test1 = split_data(data, 0.2, 42)
        _, test2 = split_data(data, 0.2, 42)
        assert test1 == test2

    def test_cv_dataset_excludes_holdout(self, small_data):
        """CV folds built from the train split never contain a hold-out rating."""
        from surprise.model_selection import KFold

        _, trainset, testset = small_data
        cv_data = trainset_to_dataset(trainset)
        train_pairs = {(r[0], r[1]) for r in cv_data.raw_ratings}
        test_pairs = {(u, i) for u, i, _ in testset}
        assert len(cv_data.raw_ratings) == trainset.n_ratings
        assert train_pairs.isdisjoint(test_pairs)
        for _, fold_test in KFold(n_splits=3, random_state=42, shuffle=True).split(cv_data):
            assert {(u, i) for u, i, _ in fold_test}.isdisjoint(test_pairs)

    @pytest.mark.parametrize("test_size", [0, 1, 1.5])
    def test_split_rejects_invalid_test_size(self, ratings_df, test_size):
        with pytest.raises(ValueError):
            split_data(build_dataset(ratings_df), test_size=test_size)


class TestValidation:
    def test_valid_data_passes(self, ratings_df):
        report = validate_ratings(ratings_df)
        assert report["is_valid"]
        assert report["errors"] == []
        assert ensure_valid(report) is report

    def test_missing_column_fails(self, ratings_df):
        report = validate_ratings(ratings_df.drop(columns=["rating"]))
        assert not report["is_valid"]
        assert "Missing required columns" in report["errors"][0]

    def test_out_of_range_rating_fails(self, ratings_df):
        df = ratings_df.copy()
        df.loc[0, "rating"] = 7
        report = validate_ratings(df)
        assert not report["is_valid"]
        assert report["checks"]["n_out_of_range"] == 1

    def test_null_and_non_numeric_fail(self, ratings_df):
        df = ratings_df.copy().astype({"rating": object})
        df.loc[0, "rating"] = None
        df.loc[1, "rating"] = "bad"
        report = validate_ratings(df)
        assert not report["is_valid"]
        assert report["checks"]["n_non_numeric_ratings"] == 1

    def test_too_little_data_fails(self, ratings_df):
        report = validate_ratings(ratings_df.head(5))
        assert not report["is_valid"]
        with pytest.raises(DataValidationError):
            ensure_valid(report)

    def test_duplicates_are_only_a_warning(self, ratings_df):
        df = pd.concat([ratings_df, ratings_df.head(3)], ignore_index=True)
        report = validate_ratings(df)
        assert report["is_valid"]
        assert report["checks"]["n_duplicate_pairs"] == 3
        assert report["warnings"]


class TestPreprocessing:
    def test_clean_removes_duplicates_keeping_latest(self, ratings_df):
        dup = ratings_df.head(1).copy()
        dup["rating"] = 1.0 if ratings_df.loc[0, "rating"] != 1.0 else 2.0
        dup["timestamp"] = ratings_df["timestamp"].max() + 1
        cleaned, report = clean_ratings(pd.concat([ratings_df, dup], ignore_index=True))

        assert report["duplicates_removed"] == 1
        assert len(cleaned) == len(ratings_df)
        row = cleaned[(cleaned.user_id == dup.user_id.iloc[0])
                      & (cleaned.item_id == dup.item_id.iloc[0])]
        assert row["rating"].iloc[0] == dup["rating"].iloc[0]

    def test_clean_drops_null_rows(self, ratings_df):
        df = ratings_df.copy()
        df.loc[0, "user_id"] = None
        cleaned, report = clean_ratings(df)
        assert report["null_rows_removed"] == 1
        assert len(cleaned) == len(ratings_df) - 1

    def test_preprocess_report(self, small_data):
        _, trainset, testset = small_data
        report = preprocess_data(trainset, testset)
        assert report["preprocessing_successful"]
        assert 0 < report["interaction_matrix"]["sparsity"] < 1

    def test_interaction_matrix_stats(self, small_data):
        _, trainset, _ = small_data
        stats = get_interaction_matrix_stats(trainset)
        assert stats["density"] + stats["sparsity"] == pytest.approx(1)


class TestUtils:
    def test_flatten_params(self):
        flat = flatten_params({"k": 40, "sim_options": {"name": "cosine", "user_based": True}})
        assert flat == {"k": 40, "sim_options.name": "cosine", "sim_options.user_based": True}

    def test_to_serializable(self):
        import numpy as np

        value = to_serializable({"a": np.float64(1.5), "b": (1, 2), "c": np.int64(3)})
        assert value == {"a": 1.5, "b": [1, 2], "c": 3}
        assert isinstance(value["a"], float)

    def test_file_sha256_is_stable(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("abc")
        assert file_sha256([path]) == file_sha256([path])
