"""Build the training dataset from the interim zone with SQL (DuckDB).

Steps: keep the latest metadata version of each paper, keep computer-science
papers with a long enough abstract, split by first-version date (train < val <
test, so the model is always evaluated on papers newer than anything it saw),
choose the classes on the training part only, and write a versioned snapshot.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import duckdb
import pandas as pd

from paper_triage.config import Config
from paper_triage.data.schema import validate_dataset

log = logging.getLogger(__name__)

LATEST_PAPERS_SQL = """
WITH ranked AS (
    SELECT *,
           row_number() OVER (
               PARTITION BY paper_id ORDER BY datestamp DESC, harvest_id DESC
           ) AS rn
    FROM read_parquet(?)
)
SELECT paper_id,
       CAST(created AS DATE)        AS created,
       title || '. ' || abstract    AS text,
       primary_category             AS label
FROM ranked
WHERE rn = 1
  AND primary_category LIKE 'cs.%'
  AND CAST(created AS DATE) >= CAST(? AS DATE)
  AND length(abstract) >= ?
ORDER BY created, paper_id
"""


@dataclass(frozen=True)
class DatasetVersion:
    path: Path
    sha256: str
    rows: int
    labels: list[str]
    splits: dict[str, int]
    date_ranges: dict[str, tuple[str, str]]

    def as_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "rows": self.rows,
            "labels": self.labels,
            "splits": self.splits,
            "date_ranges": self.date_ranges,
        }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_latest_papers(cfg: Config) -> pd.DataFrame:
    pattern = str(cfg.interim_dir / "papers" / "*.parquet")
    with duckdb.connect() as con:
        frame = con.execute(
            LATEST_PAPERS_SQL,
            [pattern, cfg.dataset.min_created, cfg.dataset.min_abstract_chars],
        ).df()
    frame["created"] = pd.to_datetime(frame["created"])
    return frame


def assign_splits(frame: pd.DataFrame, val_days: int, test_days: int) -> pd.Series:
    """Time-based split: the last `test_days` days are test, the `val_days` before are val."""
    last = frame["created"].max()
    test_start = last - timedelta(days=test_days - 1)
    val_start = test_start - timedelta(days=val_days)
    split = pd.Series("train", index=frame.index)
    split[frame["created"] >= val_start] = "val"
    split[frame["created"] >= test_start] = "test"
    return split


def build_dataset(cfg: Config) -> DatasetVersion:
    dc = cfg.dataset
    frame = load_latest_papers(cfg)
    if frame.empty:
        raise RuntimeError("no papers in the interim zone: run `paper-triage ingest` first")
    frame["split"] = assign_splits(frame, dc.val_days, dc.test_days)

    # Classes are chosen on the training part only, so the test set cannot leak into them.
    counts = frame.loc[frame["split"] == "train", "label"].value_counts()
    labels = sorted(counts.head(dc.top_k_categories).index.tolist())
    frame = frame[frame["label"].isin(labels)].copy()

    if dc.max_train_rows is not None:
        train = frame[frame["split"] == "train"]
        if len(train) > dc.max_train_rows:
            keep = train.sample(n=dc.max_train_rows, random_state=dc.seed).index
            frame = frame[(frame["split"] != "train") | frame.index.isin(keep)]

    frame = validate_dataset(frame.reset_index(drop=True))
    out_dir = cfg.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "dataset.parquet"
    frame.to_parquet(path, index=False)

    date_ranges = {
        s: (
            str(frame.loc[frame["split"] == s, "created"].min().date()),
            str(frame.loc[frame["split"] == s, "created"].max().date()),
        )
        for s in ("train", "val", "test")
    }
    version = DatasetVersion(
        path=path,
        sha256=file_sha256(path),
        rows=len(frame),
        labels=labels,
        splits={str(k): int(v) for k, v in frame["split"].value_counts().items()},
        date_ranges=date_ranges,
    )
    (out_dir / "dataset.json").write_text(json.dumps(version.as_dict(), indent=2) + "\n")
    log.info("dataset %s: %d rows, splits %s", version.sha256[:12], version.rows, version.splits)
    return version


def load_dataset(cfg: Config) -> tuple[pd.DataFrame, dict[str, object]]:
    path = cfg.processed_dir / "dataset.parquet"
    meta: dict[str, object] = json.loads((cfg.processed_dir / "dataset.json").read_text())
    return pd.read_parquet(path), meta
