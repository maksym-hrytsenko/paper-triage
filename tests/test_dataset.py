from __future__ import annotations

from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

from paper_triage.config import Config
from paper_triage.data.dataset import assign_splits, build_dataset, load_dataset
from paper_triage.data.schema import validate_papers

from .conftest import synthetic_papers


def test_build_dataset_time_split_and_manifest(cfg: Config, interim: Path) -> None:
    version = build_dataset(cfg)
    frame, meta = load_dataset(cfg)
    assert meta["sha256"] == version.sha256 and len(version.sha256) == 64
    assert set(frame["split"]) == {"train", "val", "test"}
    train_max = frame.loc[frame["split"] == "train", "created"].max()
    val = frame.loc[frame["split"] == "val", "created"]
    test_min = frame.loc[frame["split"] == "test", "created"].min()
    assert train_max < val.min() and val.max() < test_min  # no look-ahead
    assert version.splits["test"] == 3 * 12


def test_latest_version_of_a_paper_wins(cfg: Config, interim: Path) -> None:
    newer = synthetic_papers().head(1).copy()
    newer["datestamp"] = "2026-12-30"
    newer["primary_category"] = "cs.CV"
    newer["harvest_id"] = "20261231T000000Z"
    newer.to_parquet(interim / "20261231T000000Z-00001.parquet", index=False)
    build_dataset(cfg)
    frame, _ = load_dataset(cfg)
    row = frame[frame["paper_id"] == newer["paper_id"].iloc[0]]
    assert len(row) == 1 and row["label"].iloc[0] == "cs.CV"


def test_classes_come_from_train_only(cfg: Config, interim: Path) -> None:
    rare = synthetic_papers(n_days=1, per_day=30, start=pd.Timestamp("2026-12-09").date())
    rare["primary_category"] = "cs.DB"  # appears only in the test window
    rare["paper_id"] = [f"2612.9{i:04d}" for i in range(len(rare))]
    rare["harvest_id"] = "x"
    rare.to_parquet(interim / "x-00001.parquet", index=False)
    cfg.dataset.top_k_categories = 4
    version = build_dataset(cfg)
    assert "cs.DB" not in version.labels


def test_assign_splits_days() -> None:
    frame = pd.DataFrame({"created": pd.date_range("2026-12-01", periods=10, freq="D")})
    split = assign_splits(frame, val_days=2, test_days=3)
    assert split.tolist() == ["train"] * 5 + ["val"] * 2 + ["test"] * 3


def test_schema_rejects_bad_rows() -> None:
    bad = synthetic_papers(n_days=1, per_day=2)
    bad.loc[0, "paper_id"] = "not-an-id"
    bad.loc[1, "created"] = "23.12.2026"
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_papers(bad)


def test_schema_rejects_unknown_columns() -> None:
    extra = synthetic_papers(n_days=1, per_day=1)
    extra["authors"] = "Someone"  # personal data must never enter the interim zone
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_papers(extra)
