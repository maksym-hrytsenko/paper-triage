"""Typed project configuration loaded from YAML files in `configs/`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]


class IngestConfig(BaseModel):
    base_url: str = "https://oaipmh.arxiv.org/oai"
    set_spec: str = "cs"
    metadata_prefix: str = "arXiv"
    # First harvest starts here; later harvests continue from the last datestamp.
    start_date: str = "2026-09-01"
    # arXiv terms: at most one request every three seconds, one connection.
    min_interval_s: float = 3.5
    timeout_s: float = 120.0
    max_retries: int = 5
    max_pages: int | None = None  # limit for smoke runs
    user_agent: str = "paper-triage/0.1 (portfolio MLOps project; polite OAI-PMH harvester)"


class DatasetConfig(BaseModel):
    # Classes: the most frequent primary categories; the rest is dropped.
    top_k_categories: int = 10
    min_abstract_chars: int = 200
    # Time-based split on the first-version date: the newest papers are the test set.
    val_days: int = 7
    test_days: int = 7
    # Only papers first submitted on or after this date are used.
    min_created: str = "2026-09-01"
    max_train_rows: int | None = None
    seed: int = 42


class BaselineConfig(BaseModel):
    max_features: int = 100_000
    ngram_max: int = 2
    min_df: int = 3
    alpha: float = 0.25  # L2 strength, = 1 / C in older scikit-learn
    class_weight: Literal["balanced"] | None = "balanced"
    max_iter: int = 2000


class TransformerConfig(BaseModel):
    pretrained: str = "BAAI/bge-small-en-v1.5"
    max_length: int = 256
    batch_size: int = 16
    grad_accum: int = 2
    epochs: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    # "all-linear" = every linear layer except the classifier head (works for any architecture).
    lora_target_modules: str | list[str] = "all-linear"
    # Same class balancing as the baseline: weight_k = N / (K * N_k) in the loss.
    class_weight: Literal["balanced"] | None = "balanced"
    eval_every_steps: int = 500
    checkpoint_every_steps: int = 200
    max_train_rows: int | None = None
    max_eval_rows: int | None = None
    device: Literal["auto", "mps", "cpu"] = "auto"


class NightlyConfig(BaseModel):
    window_start: str = "00:30"
    window_end: str = "07:00"
    max_minutes: int = 300
    require_ac_power: bool = True
    min_battery_pct: int = 80
    # Stop (with a checkpoint) when macOS reports a CPU speed limit below this.
    min_cpu_speed_limit: int = 80
    check_every_s: int = 60


class RegistryConfig(BaseModel):
    model_name: str = "paper-triage-classifier"
    # A challenger replaces the champion only if macro-F1 improves by this much.
    min_improvement: float = 0.002
    primary_metric: str = "macro_f1"


class MonitoringConfig(BaseModel):
    psi_warn: float = 0.1
    psi_alert: float = 0.25
    f1_drop_alert: float = 0.03


class Config(BaseModel):
    name: str = "default"
    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"
    logs_dir: Path = ROOT / "logs"
    mlflow_uri: str = f"sqlite:///{ROOT / 'mlflow.db'}"
    experiment: str = "paper-triage"
    models: list[Literal["baseline", "transformer"]] = Field(
        default_factory=lambda: ["baseline", "transformer"]  # type: ignore[arg-type]
    )
    ingest: IngestConfig = IngestConfig()
    dataset: DatasetConfig = DatasetConfig()
    baseline: BaselineConfig = BaselineConfig()
    transformer: TransformerConfig = TransformerConfig()
    nightly: NightlyConfig = NightlyConfig()
    registry: RegistryConfig = RegistryConfig()
    monitoring: MonitoringConfig = MonitoringConfig()

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


def _merge(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)  # type: ignore[arg-type]
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> Config:
    """Load `configs/default.yaml`, then apply the overrides from `path` (if any)."""
    data: dict[str, object] = {}
    default = ROOT / "configs" / "default.yaml"
    if default.exists():
        data = yaml.safe_load(default.read_text()) or {}
    if path is not None:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / "configs" / p
        if p.suffix == "":
            p = p.with_suffix(".yaml")
        data = _merge(data, yaml.safe_load(p.read_text()) or {})
    cfg = Config.model_validate(data)
    for attr in ("data_dir", "artifacts_dir", "logs_dir"):
        value: Path = getattr(cfg, attr)
        if not value.is_absolute():
            setattr(cfg, attr, ROOT / value)
    return cfg
