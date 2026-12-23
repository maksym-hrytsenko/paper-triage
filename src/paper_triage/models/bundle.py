"""A model bundle: one folder that the API can serve without MLflow.

bundle/
  meta.json          kind, labels, dataset version, metrics
  model.joblib       (kind == "baseline") scikit-learn Pipeline
  hf/                (kind == "transformer") merged weights + tokenizer
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
from numpy.typing import NDArray


class Predictor(Protocol):
    labels: list[str]
    kind: str

    def predict_proba(self, texts: list[str]) -> NDArray[np.float64]: ...


class SklearnPredictor:
    kind = "baseline"

    def __init__(self, pipeline: object, labels: list[str]) -> None:
        self.pipeline = pipeline
        self.labels = labels

    def predict_proba(self, texts: list[str]) -> NDArray[np.float64]:
        proba: NDArray[np.float64] = self.pipeline.predict_proba(texts)  # type: ignore[attr-defined]
        return proba


def save_meta(bundle: Path, meta: dict[str, object]) -> None:
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def read_meta(bundle: Path) -> dict[str, object]:
    meta: dict[str, object] = json.loads((bundle / "meta.json").read_text())
    return meta


def load_bundle(bundle: Path) -> Predictor:
    meta = read_meta(bundle)
    labels = [str(x) for x in meta["labels"]]  # type: ignore[attr-defined]
    if meta["kind"] == "baseline":
        return SklearnPredictor(joblib.load(bundle / "model.joblib"), labels)
    if meta["kind"] == "transformer":
        from paper_triage.models.transformer import TransformerPredictor  # needs torch

        max_length = int(meta.get("max_length", 256))  # type: ignore[call-overload]
        return TransformerPredictor.from_dir(bundle / "hf", labels, max_length)
    raise ValueError(f"unknown model kind: {meta['kind']}")
