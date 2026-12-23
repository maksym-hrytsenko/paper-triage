from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from paper_triage.config import Config

FIXTURES = Path(__file__).parent / "fixtures"

TOPICS = {
    "cs.LG": "gradient descent optimisation loss neural network training regularisation",
    "cs.CV": "image segmentation pixels convolutional detection camera video",
    "cs.CL": "language model tokens translation parsing sentences corpus",
    "cs.RO": "robot manipulation grasping control locomotion planning arm",
}


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config(
        name="test",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        logs_dir=tmp_path / "logs",
        mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        experiment="test",
        models=["baseline"],
    )
    c.ingest.min_interval_s = 0.0
    c.dataset.min_created = "2026-11-01"
    c.dataset.min_abstract_chars = 20
    c.dataset.top_k_categories = 4
    c.dataset.val_days = 3
    c.dataset.test_days = 3
    c.baseline.min_df = 1
    c.baseline.max_iter = 500
    return c


def synthetic_papers(
    n_days: int = 20, per_day: int = 12, start: date = date(2026, 11, 20)
) -> pd.DataFrame:
    """Invented papers: each topic has its own vocabulary plus shared filler words."""
    rows = []
    labels = list(TOPICS)
    for d in range(n_days):
        day = start + timedelta(days=d)
        for i in range(per_day):
            label = labels[(d + i) % len(labels)]
            words = TOPICS[label].split()
            text = " ".join(words[(i + j) % len(words)] for j in range(25))
            rows.append(
                {
                    "paper_id": f"2611.{d:02d}{i:03d}",
                    "datestamp": day.isoformat(),
                    "created": day.isoformat(),
                    "updated": None,
                    "title": f"Study {d}-{i} of {words[0]}",
                    "abstract": f"We present a study. {text}. Results are promising for the field.",
                    "primary_category": label,
                    "categories": label,
                    "license": None,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def interim(cfg: Config) -> Path:
    folder = cfg.interim_dir / "papers"
    folder.mkdir(parents=True)
    frame = synthetic_papers()
    frame["harvest_id"] = "20261201T000000Z"
    frame.to_parquet(folder / "20261201T000000Z-00001.parquet", index=False)
    return folder
