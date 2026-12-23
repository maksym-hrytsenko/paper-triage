"""Model registry (MLflow): register bundles, compare challenger with champion, export.

Aliases on the registered model:
    challenger  the newest finished model
    champion    the model that is served; replaced only when a challenger beats it
                on the *current* validation set by at least `min_improvement`
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from paper_triage.config import Config
from paper_triage.data.dataset import load_dataset
from paper_triage.evaluate import evaluate
from paper_triage.models.bundle import load_bundle, read_meta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
log = logging.getLogger(__name__)


class BundleModel(mlflow.pyfunc.PythonModel):  # type: ignore[misc,name-defined]
    """pyfunc wrapper so the bundle can also be served with `mlflow models serve`."""

    def load_context(self, context: Any) -> None:
        self.predictor = load_bundle(Path(context.artifacts["bundle"]))

    def predict(self, context: Any, model_input: pd.DataFrame) -> pd.DataFrame:
        proba = self.predictor.predict_proba(model_input["text"].astype(str).tolist())
        out = pd.DataFrame(proba, columns=self.predictor.labels)
        out.insert(0, "label", [self.predictor.labels[i] for i in proba.argmax(axis=1)])
        return out


def log_bundle_model(cfg: Config, bundle: Path) -> str:
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=BundleModel(),
        artifacts={"bundle": str(bundle)},
        registered_model_name=cfg.registry.model_name,
        pip_requirements=["paper-triage"],
    )
    version = str(info.registered_model_version)
    client = MlflowClient(cfg.mlflow_uri)
    client.set_registered_model_alias(cfg.registry.model_name, "challenger", version)
    return version


@dataclass
class PromotionDecision:
    challenger: str | None
    champion_before: str | None
    champion_after: str | None
    challenger_score: float | None
    champion_score: float | None
    promoted: bool
    reason: str


def _alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def download_bundle(cfg: Config, version: str, dest: Path) -> Path:
    uri = f"models:/{cfg.registry.model_name}/{version}"
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dest)))
    return local / "artifacts" / "bundle"


def score_version(cfg: Config, version: str, workdir: Path) -> float:
    """Evaluate a registered version on the current validation split."""
    frame, _meta = load_dataset(cfg)
    bundle = download_bundle(cfg, version, workdir / f"v{version}")
    predictor = load_bundle(bundle)
    labels = predictor.labels
    val = frame[(frame["split"] == "val") & frame["label"].isin(labels)]
    if val.empty:
        return float("nan")
    index = {label: i for i, label in enumerate(labels)}
    y = np.array([index[x] for x in val["label"]])
    texts = val["text"].tolist()
    proba = np.concatenate(
        [predictor.predict_proba(texts[i : i + 256]) for i in range(0, len(texts), 256)]
    )
    return float(evaluate(y, proba, labels, n_boot=200).metrics[cfg.registry.primary_metric])


def promote(cfg: Config, candidates: list[str] | None = None) -> PromotionDecision:
    """Pick the best candidate on current val; make it champion if it beats the champion."""
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    client = MlflowClient(cfg.mlflow_uri)
    name = cfg.registry.model_name
    champion = _alias_version(client, name, "champion")
    if not candidates:
        latest = _alias_version(client, name, "challenger")
        candidates = [latest] if latest else []
    candidates = [c for c in candidates if c and c != champion]
    if not candidates:
        return PromotionDecision(None, champion, champion, None, None, False, "no new candidate")

    workdir = cfg.artifacts_dir / "registry_eval"
    shutil.rmtree(workdir, ignore_errors=True)
    scores = {v: score_version(cfg, v, workdir) for v in candidates}
    best = max(scores, key=lambda v: scores[v])
    client.set_registered_model_alias(name, "challenger", best)
    champ_score = score_version(cfg, champion, workdir) if champion else None
    shutil.rmtree(workdir, ignore_errors=True)

    if champion is None or champ_score is None or np.isnan(champ_score):
        promoted, reason = True, "no champion yet"
    elif scores[best] >= champ_score + cfg.registry.min_improvement:
        promoted, reason = True, f"{scores[best]:.4f} >= {champ_score:.4f} + margin"
    else:
        promoted, reason = False, f"{scores[best]:.4f} < {champ_score:.4f} + margin"
    if promoted:
        client.set_registered_model_alias(name, "champion", best)
    for version, score in scores.items():
        client.set_model_version_tag(
            name, version, f"val_{cfg.registry.primary_metric}_at_promotion", f"{score:.4f}"
        )
    decision = PromotionDecision(
        best, champion, best if promoted else champion, scores[best], champ_score, promoted, reason
    )
    log.info("promotion: %s", decision)
    return decision


def export_champion(cfg: Config, dest: Path | None = None) -> Path:
    """Copy the champion bundle to `artifacts/serving/champion` for the API and Docker."""
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    client = MlflowClient(cfg.mlflow_uri)
    version = _alias_version(client, cfg.registry.model_name, "champion")
    if version is None:
        raise RuntimeError("no champion in the registry yet: run training and `promote` first")
    target = dest or cfg.artifacts_dir / "serving" / "champion"
    tmp = target.with_name(target.name + ".download")
    shutil.rmtree(tmp, ignore_errors=True)
    bundle = download_bundle(cfg, version, tmp)
    meta = read_meta(bundle)
    meta["registry_version"] = version
    from paper_triage.models.bundle import save_meta

    save_meta(bundle, meta)
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(bundle), str(target))
    shutil.rmtree(tmp, ignore_errors=True)
    return target
