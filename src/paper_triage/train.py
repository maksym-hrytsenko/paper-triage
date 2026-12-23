"""Train one model on the current dataset snapshot and log everything to MLflow."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from paper_triage.config import Config
from paper_triage.data.dataset import load_dataset
from paper_triage.evaluate import EvalResult, evaluate
from paper_triage.models.baseline import save_baseline, train_baseline
from paper_triage.models.bundle import Predictor, save_meta
from paper_triage.nightly.guard import Guard, read_machine_state

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
log = logging.getLogger(__name__)

Kind = Literal["baseline", "transformer"]


@dataclass
class TrainResult:
    kind: str
    status: str
    run_id: str | None
    model_version: str | None
    val: dict[str, float] | None
    test: dict[str, float] | None
    seconds: float
    reason: str | None = None


def _split(frame: pd.DataFrame, labels: list[str], name: str) -> tuple[list[str], list[int]]:
    part = frame[frame["split"] == name]
    index = {label: i for i, label in enumerate(labels)}
    return part["text"].tolist(), [index[x] for x in part["label"]]


def _flatten(prefix: str, obj: dict[str, object]) -> dict[str, object]:
    return {f"{prefix}.{k}": v for k, v in obj.items()}


def _log_eval(mlflow: object, split: str, result: EvalResult, folder: Path) -> None:
    import mlflow as _m

    _m.log_metrics({f"{split}_{k}": v for k, v in result.metrics.items()})
    (folder / f"{split}_report.json").write_text(
        json.dumps(
            {
                "metrics": result.metrics,
                "per_class": result.per_class,
                "labels": result.labels,
                "confusion": result.confusion,
            },
            indent=2,
        )
    )


def train_model(cfg: Config, kind: Kind, guard: Guard | None = None) -> TrainResult:
    import mlflow

    from paper_triage.registry import log_bundle_model

    frame, meta = load_dataset(cfg)
    labels = [str(x) for x in meta["labels"]]  # type: ignore[attr-defined]
    sha = str(meta["sha256"])
    x_tr, y_tr = _split(frame, labels, "train")
    x_va, y_va = _split(frame, labels, "val")
    x_te, y_te = _split(frame, labels, "test")
    guard = guard or Guard(cfg.nightly)

    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(cfg.experiment)
    started = time.monotonic()
    with mlflow.start_run(run_name=f"{kind}-{time.strftime('%Y%m%d-%H%M')}") as run:
        mlflow.set_tags(
            {
                "model_kind": kind,
                "dataset_sha256": sha,
                "config_name": cfg.name,
                "host_machine": platform.machine(),
                "python": platform.python_version(),
            }
        )
        mlflow.log_params(_flatten("dataset", cfg.dataset.model_dump()))
        mlflow.log_params({"dataset.rows": meta["rows"], "dataset.n_labels": len(labels)})
        mlflow.log_input(
            mlflow.data.from_pandas(  # type: ignore[attr-defined]
                frame[["paper_id", "label", "split"]],
                source=str(meta["path"]),
                name=f"papers-{sha[:12]}",
            ),
            context="training",
        )
        mlflow.log_dict(meta, "dataset.json")
        mlflow.log_dict(read_machine_state().as_dict(), "machine_state.json")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            predictor: Predictor
            extra: dict[str, object] = {}
            ckpt: Path | None = None
            if kind == "baseline":
                mlflow.log_params(_flatten("baseline", cfg.baseline.model_dump()))
                predictor = train_baseline(x_tr, y_tr, labels, cfg.baseline)
                save_baseline(predictor, bundle)  # type: ignore[arg-type]
                status, reason = "finished", None
            else:
                from paper_triage.models.transformer import LoraTrainer, run_key

                tc = cfg.transformer
                mlflow.log_params(_flatten("transformer", tc.model_dump()))
                if tc.max_train_rows is not None and len(x_tr) > tc.max_train_rows:
                    rng = np.random.default_rng(cfg.dataset.seed)
                    pick = rng.choice(len(x_tr), tc.max_train_rows, replace=False)
                    x_tr = [x_tr[i] for i in pick]
                    y_tr = [y_tr[i] for i in pick]
                if tc.max_eval_rows is not None:
                    x_va, y_va = x_va[: tc.max_eval_rows], y_va[: tc.max_eval_rows]
                    x_te, y_te = x_te[: tc.max_eval_rows], y_te[: tc.max_eval_rows]
                key = run_key(tc, sha, labels)
                ckpt = cfg.artifacts_dir / "checkpoints" / key
                trainer = LoraTrainer(tc, labels, ckpt, seed=cfg.dataset.seed)
                mlflow.log_params(
                    {
                        "transformer.trainable_params": trainer.param_counts["trainable"],
                        "transformer.total_params": trainer.param_counts["total"],
                        "transformer.device_resolved": str(trainer.device),
                        "transformer.checkpoint_key": key,
                    }
                )
                outcome = trainer.train(x_tr, y_tr, guard, val=(x_va, y_va))
                for row in outcome.history:
                    step = int(row["step"])
                    mlflow.log_metrics({k: v for k, v in row.items() if k != "step"}, step=step)
                mlflow.log_metrics(
                    {
                        "train_seconds_total": outcome.seconds,
                        "train_steps": outcome.steps,
                        "train_epochs_done": outcome.epochs_done,
                    }
                )
                status, reason = outcome.status, outcome.reason
                if status != "finished":
                    mlflow.set_tag("status", "interrupted")
                    mlflow.set_tag("interrupt_reason", reason or "")
                    log.warning("transformer interrupted (%s); resume next night", reason)
                    return TrainResult(
                        kind,
                        status,
                        run.info.run_id,
                        None,
                        None,
                        None,
                        time.monotonic() - started,
                        reason,
                    )
                trainer.export(bundle / "hf")
                from paper_triage.models.transformer import TransformerPredictor

                predictor = TransformerPredictor.from_dir(bundle / "hf", labels, tc.max_length)
                extra = {
                    "param_counts": trainer.param_counts,
                    "max_length": tc.max_length,
                    "pretrained": tc.pretrained,
                }

            fit_seconds = time.monotonic() - started
            reports = Path(tmp) / "reports"
            reports.mkdir()
            val_res = evaluate(np.array(y_va), _proba(predictor, x_va), labels)
            test_res = evaluate(np.array(y_te), _proba(predictor, x_te), labels)
            _log_eval(mlflow, "val", val_res, reports)
            _log_eval(mlflow, "test", test_res, reports)
            mlflow.log_artifacts(str(reports), "reports")
            mlflow.log_metric("fit_seconds", fit_seconds)
            save_meta(
                bundle,
                {
                    "kind": kind,
                    "labels": labels,
                    "dataset_sha256": sha,
                    "dataset_date_ranges": meta["date_ranges"],
                    "run_id": run.info.run_id,
                    "val_metrics": val_res.metrics,
                    "test_metrics": test_res.metrics,
                    **extra,
                },
            )
            version = log_bundle_model(cfg, bundle)
            if ckpt is not None:  # the model is registered; the checkpoint is no longer needed
                shutil.rmtree(ckpt, ignore_errors=True)
        mlflow.set_tag("status", status)
    return TrainResult(
        kind,
        status,
        run.info.run_id,
        version,
        val_res.metrics,
        test_res.metrics,
        time.monotonic() - started,
        reason,
    )


def _proba(predictor: Predictor, texts: list[str], batch: int = 256) -> np.ndarray:
    parts = [predictor.predict_proba(texts[i : i + batch]) for i in range(0, len(texts), batch)]
    return np.concatenate(parts)
