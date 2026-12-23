"""Data contracts: pandera schemas checked at the boundaries of the pipeline."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

ARXIV_ID = r"^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})$"
CATEGORY = r"^[a-z\-]+(\.[A-Za-z\-]+)?$"
DATE = r"^\d{4}-\d{2}-\d{2}$"

PAPERS = pa.DataFrameSchema(
    {
        "paper_id": pa.Column(str, pa.Check.str_matches(ARXIV_ID)),
        "datestamp": pa.Column(str, pa.Check.str_matches(DATE)),
        "created": pa.Column(str, pa.Check.str_matches(DATE)),
        "updated": pa.Column(str, pa.Check.str_matches(DATE), nullable=True),
        "title": pa.Column(str, pa.Check.str_length(min_value=1)),
        "abstract": pa.Column(str, pa.Check.str_length(min_value=1)),
        "primary_category": pa.Column(str, pa.Check.str_matches(CATEGORY)),
        "categories": pa.Column(str),
        "license": pa.Column(str, nullable=True),
    },
    strict=True,
    coerce=True,
    name="papers",
)

DATASET = pa.DataFrameSchema(
    {
        "paper_id": pa.Column(str, unique=True),
        "created": pa.Column("datetime64[ns]"),
        "text": pa.Column(str, pa.Check.str_length(min_value=50)),
        "label": pa.Column(str),
        "split": pa.Column(str, pa.Check.isin(["train", "val", "test"])),
    },
    checks=[
        # Every split must exist and contain more than one class.
        pa.Check(lambda df: df["split"].nunique() == 3, error="missing split"),
        pa.Check(
            lambda df: df.groupby("split")["label"].nunique().min() > 1,
            error="a split has a single class",
        ),
    ],
    strict=True,
    coerce=True,
    name="dataset",
)


def validate_papers(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate one harvested page; raises `pandera.errors.SchemaErrors` on bad rows."""
    validated: pd.DataFrame = PAPERS.validate(frame, lazy=True)
    return validated


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    validated: pd.DataFrame = DATASET.validate(frame, lazy=True)
    return validated
