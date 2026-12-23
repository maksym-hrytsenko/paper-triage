"""Prefect flows: the nightly cycle ingest -> dataset -> train -> promote -> export -> monitor.

Prefect runs the flow in this process (no server needed); it adds retries,
per-task timeouts, logs and a run history (`prefect server start` shows it).
The same steps are available one by one from the CLI.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from paper_triage.config import Config, load_config
from paper_triage.nightly.guard import Guard, is_night, preflight_problems, read_machine_state

log = logging.getLogger(__name__)


@task(retries=2, retry_delay_seconds=120, timeout_seconds=3 * 3600, cache_policy=NO_CACHE)
def ingest_task(cfg: Config, max_pages: int | None = None) -> dict[str, object]:
    from paper_triage.ingest.oai import Harvester

    result = Harvester(cfg).run(max_pages=max_pages)
    return result.__dict__


@task(cache_policy=NO_CACHE)
def dataset_task(cfg: Config) -> dict[str, object]:
    from paper_triage.data.dataset import build_dataset

    return build_dataset(cfg).as_dict()


@task(cache_policy=NO_CACHE)
def train_task(cfg: Config, kind: str, guard: Guard) -> dict[str, object]:
    from paper_triage.train import train_model

    return train_model(cfg, kind, guard).__dict__  # type: ignore[arg-type]


@task(cache_policy=NO_CACHE)
def promote_task(cfg: Config, versions: list[str]) -> dict[str, object]:
    from paper_triage.registry import promote

    return promote(cfg, versions).__dict__


@task(cache_policy=NO_CACHE)
def export_task(cfg: Config) -> str:
    from paper_triage.registry import export_champion

    return str(export_champion(cfg))


@task(cache_policy=NO_CACHE)
def monitor_task(cfg: Config, bundle: str) -> dict[str, object]:
    from paper_triage.models.bundle import load_bundle, read_meta
    from paper_triage.monitoring.drift import run_monitoring

    path = Path(bundle)
    return run_monitoring(cfg, load_bundle(path), read_meta(path)).as_dict()


@flow(name="paper-triage-nightly", log_prints=True)
def nightly_flow(
    config: str | None = None,
    force: bool = False,
    max_pages: int | None = None,
    max_minutes: float | None = None,
    skip_ingest: bool = False,
) -> dict[str, object]:
    logger = get_run_logger()
    cfg = load_config(config)
    machine = read_machine_state()
    summary: dict[str, object] = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "config": cfg.name,
        "machine": machine.as_dict(),
    }
    if not force and not is_night(cfg.nightly):
        summary["skipped"] = "outside the night window"
        logger.warning(
            "outside the night window %s-%s; use --force",
            cfg.nightly.window_start,
            cfg.nightly.window_end,
        )
        return _finish(cfg, summary)
    problems = preflight_problems(machine, cfg.nightly)
    if problems and not force:
        summary["skipped"] = "; ".join(problems)
        logger.warning("preflight failed: %s", summary["skipped"])
        return _finish(cfg, summary)
    if machine.lid_closed and machine.sleep_disabled is False:
        logger.warning("lid is closed and SleepDisabled=0: turn Ajar on or the Mac will sleep")

    guard = Guard(cfg.nightly, max_minutes=max_minutes)
    guard.install_signal_handlers()
    if not skip_ingest:
        summary["ingest"] = ingest_task(cfg, max_pages)
    summary["dataset"] = dataset_task(cfg)
    trained: list[dict[str, object]] = []
    for kind in cfg.models:
        if guard.should_stop():
            break
        trained.append(train_task(cfg, kind, guard))
    summary["train"] = trained
    versions = [str(t["model_version"]) for t in trained if t.get("model_version")]
    if versions:
        summary["promotion"] = promote_task(cfg, versions)
    try:
        bundle = export_task(cfg)
        summary["serving_bundle"] = bundle
        summary["monitoring"] = monitor_task(cfg, bundle)
    except RuntimeError as exc:
        summary["export_error"] = str(exc)
    return _finish(cfg, summary)


def _finish(cfg: Config, summary: dict[str, object]) -> dict[str, object]:
    summary["finished"] = datetime.now().isoformat(timespec="seconds")
    out = cfg.logs_dir / "runs"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"nightly-{stamp}.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary
