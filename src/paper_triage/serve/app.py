"""FastAPI service: POST /predict, GET /health, GET /model, GET /metrics (Prometheus)."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from paper_triage.models.bundle import Predictor, load_bundle, read_meta

DEFAULT_BUNDLE = Path(__file__).resolve().parents[3] / "artifacts" / "serving" / "champion"

REQUESTS = Counter("paper_triage_requests_total", "Prediction requests", ["status"])
LATENCY = Histogram(
    "paper_triage_predict_seconds",
    "Prediction latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTED = Counter("paper_triage_predicted_total", "Predicted labels", ["label"])
CONFIDENCE = Histogram(
    "paper_triage_confidence",
    "Top-1 probability",
    buckets=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
)
MODEL_INFO = Gauge("paper_triage_model_info", "Served model", ["kind", "version", "dataset"])


class PaperIn(BaseModel):
    title: str = Field(default="", max_length=1_000)
    abstract: str = Field(min_length=50, max_length=10_000)


class PredictIn(BaseModel):
    papers: list[PaperIn] = Field(min_length=1, max_length=64)
    top_k: int = Field(default=3, ge=1, le=10)


class Scored(BaseModel):
    label: str
    probability: float


class PredictOut(BaseModel):
    model_version: str | None
    predictions: list[list[Scored]]


class State:
    def __init__(self) -> None:
        self.predictor: Predictor | None = None
        self.meta: dict[str, object] = {}


state = State()


def load(bundle: Path) -> None:
    state.predictor = load_bundle(bundle)
    state.meta = read_meta(bundle)
    MODEL_INFO.labels(
        kind=str(state.meta.get("kind")),
        version=str(state.meta.get("registry_version")),
        dataset=str(state.meta.get("dataset_sha256", ""))[:12],
    ).set(1)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    bundle = Path(os.environ.get("PAPER_TRIAGE_BUNDLE", DEFAULT_BUNDLE))
    if (bundle / "meta.json").exists():
        load(bundle)
    yield


app = FastAPI(title="Paper Triage", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok" if state.predictor else "no-model",
        "model_loaded": bool(state.predictor),
    }


@app.get("/model")
def model_info() -> dict[str, object]:
    if not state.predictor:
        raise HTTPException(503, "model not loaded")
    keep = (
        "kind",
        "labels",
        "registry_version",
        "dataset_sha256",
        "dataset_date_ranges",
        "test_metrics",
        "run_id",
    )
    return {k: state.meta.get(k) for k in keep}


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn) -> PredictOut:
    if not state.predictor:
        REQUESTS.labels(status="unavailable").inc()
        raise HTTPException(503, "model not loaded")
    started = time.perf_counter()
    texts = [f"{p.title}. {p.abstract}" if p.title else p.abstract for p in body.papers]
    proba = state.predictor.predict_proba(texts)
    labels = state.predictor.labels
    results = []
    for row in proba:
        order = row.argsort()[::-1][: body.top_k]
        results.append(
            [Scored(label=labels[i], probability=round(float(row[i]), 4)) for i in order]
        )
        PREDICTED.labels(label=labels[order[0]]).inc()
        CONFIDENCE.observe(float(row[order[0]]))
    LATENCY.observe(time.perf_counter() - started)
    REQUESTS.labels(status="ok").inc()
    return PredictOut(model_version=str(state.meta.get("registry_version")), predictions=results)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
