"""Command line: `paper-triage <command> [--config smoke]`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime

from paper_triage.config import Config, load_config


def setup_logging(cfg: Config, name: str) -> None:
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(cfg.logs_dir / f"{name}-{stamp}.log"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    for noisy in ("httpx", "httpcore", "urllib3", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # Prefect runs a temporary local server per flow; keep its state inside the project
    # and switch off its telemetry (it otherwise competes for the SQLite lock).
    from paper_triage.config import ROOT

    os.environ.setdefault("PREFECT_HOME", str(ROOT / ".prefect"))
    os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    parser = argparse.ArgumentParser(prog="paper-triage")
    parser.add_argument("--config", default=None, help="configs/<name>.yaml with overrides")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="harvest new arXiv cs metadata (resumable)")
    p_ing.add_argument("--max-pages", type=int, default=None)
    sub.add_parser("build", help="build the versioned dataset snapshot")
    p_tr = sub.add_parser("train", help="train one model and register it")
    p_tr.add_argument("kind", choices=["baseline", "transformer"])
    p_tr.add_argument("--max-minutes", type=float, default=None)
    p_pr = sub.add_parser("promote", help="compare challenger(s) with the champion")
    p_pr.add_argument("versions", nargs="*")
    sub.add_parser("export", help="copy the champion bundle for serving")
    sub.add_parser("monitor", help="drift and live-quality report for the champion")
    p_n = sub.add_parser("nightly", help="the full cycle (Prefect flow)")
    p_n.add_argument("--force", action="store_true", help="run outside the night window")
    p_n.add_argument("--max-pages", type=int, default=None)
    p_n.add_argument("--max-minutes", type=float, default=None)
    p_n.add_argument("--skip-ingest", action="store_true")
    p_s = sub.add_parser("serve", help="run the API")
    p_s.add_argument("--host", default="127.0.0.1")
    p_s.add_argument("--port", type=int, default=8000)
    sub.add_parser("machine", help="print power, thermal and sleep state")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg, args.command)

    if args.command == "ingest":
        from paper_triage.ingest.oai import Harvester

        _print(Harvester(cfg).run(max_pages=args.max_pages).__dict__)
    elif args.command == "build":
        from paper_triage.data.dataset import build_dataset

        _print(build_dataset(cfg).as_dict())
    elif args.command == "train":
        from paper_triage.nightly.guard import Guard
        from paper_triage.train import train_model

        guard = Guard(cfg.nightly, max_minutes=args.max_minutes)
        guard.install_signal_handlers()
        _print(train_model(cfg, args.kind, guard).__dict__)
    elif args.command == "promote":
        from paper_triage.registry import promote

        _print(promote(cfg, args.versions or None).__dict__)
    elif args.command == "export":
        from paper_triage.registry import export_champion

        _print({"bundle": str(export_champion(cfg))})
    elif args.command == "monitor":
        from paper_triage.models.bundle import load_bundle, read_meta
        from paper_triage.monitoring.drift import run_monitoring

        bundle = cfg.artifacts_dir / "serving" / "champion"
        _print(run_monitoring(cfg, load_bundle(bundle), read_meta(bundle)).as_dict())
    elif args.command == "nightly":
        from paper_triage.pipeline import nightly_flow

        summary = nightly_flow(
            config=args.config,
            force=args.force,
            max_pages=args.max_pages,
            max_minutes=args.max_minutes,
            skip_ingest=args.skip_ingest,
        )
        _print(summary)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("paper_triage.serve.app:app", host=args.host, port=args.port)
    elif args.command == "machine":
        from paper_triage.nightly.guard import read_machine_state

        _print(read_machine_state().as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
