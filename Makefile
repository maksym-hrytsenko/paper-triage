# Everyday commands. `make help` lists them.
SHELL := /bin/zsh
UV    := VIRTUAL_ENV= uv
RUN   := $(UV) run --all-extras
CLI   := $(RUN) paper-triage
CONFIG ?=
CFG   := $(if $(CONFIG),--config $(CONFIG),)

.PHONY: help setup lint format typecheck test test-fast check smoke ingest build train-baseline \
        train-transformer promote export monitor nightly nightly-now serve mlflow-ui prefect-ui \
        docker-build docker-up docker-down schedule unschedule analysis guide clean-smoke

help: ## Show this list
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-18s %s\n", $$1, $$2}'

setup: ## Create .venv with all extras and install the git hooks
	$(UV) sync --all-extras
	$(UV) run pre-commit install

lint: ## ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Auto-format and fix lint
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck: ## mypy (strict)
	$(UV) run mypy

test: ## All tests (the LoRA test downloads a 17 MB model once)
	$(RUN) pytest --cov --cov-report=term-missing:skip-covered

test-fast: ## Tests without torch and network
	$(RUN) pytest -m "not deep and not network"

check: lint typecheck test ## Everything CI runs

smoke: clean-smoke ## Minutes-long end-to-end run of the whole cycle (configs/smoke.yaml)
	$(CLI) --config smoke nightly --force

ingest: ## Harvest new metadata (resumable)
	$(CLI) $(CFG) ingest

build: ## Build the versioned dataset snapshot
	$(CLI) $(CFG) build

train-baseline: ## Train + register TF-IDF/logistic regression
	$(CLI) $(CFG) train baseline

train-transformer: ## Train + register the LoRA transformer (resumable)
	$(CLI) $(CFG) train transformer

promote: ## Challenger vs champion on the current validation split
	$(CLI) $(CFG) promote

export: ## Copy the champion bundle to artifacts/serving/champion
	$(CLI) $(CFG) export

monitor: ## Drift + live-quality report (artifacts/monitoring/)
	$(CLI) $(CFG) monitor

nightly: ## The nightly flow (respects the night window and power checks)
	./scripts/nightly.sh

nightly-now: ## The nightly flow right now, ignoring the window
	./scripts/nightly.sh --force

serve: ## API on http://127.0.0.1:8000 (docs at /docs)
	$(CLI) serve

mlflow-ui: ## MLflow UI on http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

prefect-ui: ## Prefect UI with the flow-run history
	PREFECT_HOME=$(CURDIR)/.prefect $(RUN) prefect server start

docker-build: ## Build the serving image
	docker build -f docker/Dockerfile -t paper-triage-api .

docker-up: export ## API + Prometheus + Grafana
	docker compose up --build -d

docker-down:
	docker compose down

schedule: ## Install the LaunchAgent (every night at 01:00)
	./scripts/schedule.sh

unschedule: ## Remove the LaunchAgent
	./scripts/schedule.sh --remove

analysis: ## Re-count vacancy requirements: make analysis DB=/path/to/jobradar.db
	$(UV) run python analysis/job_market.py $(DB) reports/job_market

guide: ## Build the PDF guide (docs/guide/paper-triage-guide.pdf)
	$(MAKE) -C docs/guide

clean-smoke:
	rm -rf artifacts/smoke
