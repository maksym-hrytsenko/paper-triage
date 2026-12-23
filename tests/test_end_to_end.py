"""Offline end-to-end check.

dataset -> baseline -> MLflow registry -> export -> API -> monitoring
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paper_triage.config import Config
from paper_triage.data.dataset import build_dataset
from paper_triage.models.bundle import load_bundle, read_meta

mlflow = pytest.importorskip("mlflow")


def test_full_cycle(cfg: Config, interim: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from paper_triage.monitoring.drift import run_monitoring
    from paper_triage.registry import export_champion, promote
    from paper_triage.train import train_model

    build_dataset(cfg)
    first = train_model(cfg, "baseline")
    assert first.status == "finished" and first.model_version == "1"
    assert first.test is not None and first.test["macro_f1"] > 0.9  # topics are separable

    decision = promote(cfg)
    assert decision.promoted and decision.champion_after == "1"

    # Same data, same model: the second version must not replace the champion.
    second = train_model(cfg, "baseline")
    decision2 = promote(cfg, [str(second.model_version)])
    assert not decision2.promoted and decision2.champion_after == "1"

    bundle = export_champion(cfg)
    meta = read_meta(bundle)
    assert meta["registry_version"] == "1" and meta["kind"] == "baseline"

    report = run_monitoring(cfg, load_bundle(bundle), meta)
    assert report.status in {"ok", "warn", "alert"}
    assert (cfg.artifacts_dir / "monitoring" / "drift.prom").exists()

    monkeypatch.setenv("PAPER_TRIAGE_BUNDLE", str(bundle))
    from paper_triage.serve.app import app

    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        body = {
            "papers": [
                {
                    "title": "Robots",
                    "abstract": "robot manipulation grasping control locomotion planning arm robot",
                }
            ],
            "top_k": 2,
        }
        resp = client.post("/predict", json=body)
        assert resp.status_code == 200
        top = resp.json()["predictions"][0]
        assert top[0]["label"] == "cs.RO" and len(top) == 2
        assert client.post("/predict", json={"papers": [{"abstract": "short"}]}).status_code == 422
        metrics = client.get("/metrics").text
        assert 'paper_triage_predicted_total{label="cs.RO"}' in metrics
        assert client.get("/model").json()["registry_version"] == "1"
