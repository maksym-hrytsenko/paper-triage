# Paper Triage

A text classifier that routes new Computer Science paper abstracts to their primary topic (10 categories, e.g. `cs.CV`, `cs.CL`, `cs.CR`). It is built as a complete, small-scale MLOps project: polite data harvesting, data contracts, versioned snapshots, experiment tracking, a model registry with champion/challenger promotion, a containerised API with metrics, drift monitoring and an unattended nightly training run on a laptop.

The model is not the point here. The point is the loop around it, and that every number below comes from a real run.

> Status: learning and portfolio project, private repository. Data: arXiv metadata (CC0) via OAI-PMH. Training hardware: one MacBook (Apple M5, 16 GB), at night only.

## What it does

- **Ingest.** Harvests CS paper metadata from the arXiv OAI-PMH endpoint: one request every 3.5 s, one connection, `Retry-After` honoured, resumable from a checkpoint. Raw pages are stored immutably. Authors and comments are dropped and e-mails masked before anything is stored.
- **Validate and version.** pandera schemas act as data contracts. DuckDB SQL builds a dataset snapshot (latest version of each paper, time-based split, classes chosen on train only) with a SHA-256 manifest.
- **Train.** Two models:
  - a TF-IDF + logistic regression baseline;
  - `BAAI/bge-small-en-v1.5` fine-tuned with LoRA on Apple MPS, with checkpoints and auto-resume.
- **Track and register.** Every run goes to MLflow with its params, dataset digest, metrics, bootstrap confidence intervals and machine state. New models get the `challenger` alias. `promote` compares the challenger with the `champion` on the current validation split and only switches when the gain is at least `min_improvement`.
- **Serve.** FastAPI (`/predict`, `/health`, `/model`, `/metrics`) runs in a multi-stage, non-root Docker image. Prometheus and Grafana come via docker compose.
- **Monitor.** Drift report on label PSI and χ², text-length PSI and KS, out-of-vocabulary rate, prediction PSI and live macro-F1, written as JSON, Markdown and Prometheus text format.
- **Run nightly.** launchd starts a Prefect flow at 01:00. It checks the time window (00:30–07:00), the power source, battery, thermal state and sleep settings. A run-time limit, a watchdog, `caffeinate` and a lock file protect it. Any stop ends in a checkpoint, and the next night continues.

## Architecture

```mermaid
flowchart LR
  A[arXiv OAI-PMH<br/>CC0 metadata] -->|1 req / 3.5 s,<br/>resumption token| B[(raw zone<br/>XML.gz)]
  B --> C[parse + pandera<br/>PAPERS schema]
  C --> D[(interim<br/>Parquet)]
  D -->|DuckDB SQL: latest version,<br/>time split| E[(snapshot<br/>Parquet + SHA-256)]
  E --> F1[baseline<br/>TF-IDF + LogReg]
  E --> F2[bge-small + LoRA<br/>MPS, checkpoints]
  F1 & F2 --> G[(MLflow tracking<br/>+ registry)]
  G -->|challenger vs champion<br/>on current val| H{promote}
  H --> I[export champion]
  I --> J[FastAPI in Docker]
  J -->|/metrics| K[Prometheus + Grafana]
  I --> L[drift report]
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (in Ukrainian, like the rest of `docs/`).

## How the models work

Both models read the same text, `"<title>. <abstract>"`, and return probabilities for 10 classes. Both are saved as the same bundle (`meta.json` plus the model), so the registry, the API and monitoring do not care which one is inside.

**Baseline: TF-IDF + logistic regression** ([models/baseline.py](src/paper_triage/models/baseline.py)).

```mermaid
flowchart LR
  T[title. abstract] --> V[words + bigrams<br/>vocabulary 100,000 terms]
  V --> X[sublinear TF-IDF<br/>L2-normalised sparse vector]
  X --> L["softmax regression<br/>W: 10×100,000, L2, balanced class weights"]
  L --> P[class probabilities]
```

The champion has 1,000,010 parameters; L-BFGS converged in 177 iterations.

**Transformer: `bge-small-en-v1.5` + LoRA** ([models/transformer.py](src/paper_triage/models/transformer.py)).

```mermaid
flowchart TB
  T[title. abstract] --> K[WordPiece tokenizer<br/>truncate to 256 tokens]
  K --> E[embeddings, 384-d<br/>frozen]
  E --> B["12 encoder blocks: self-attention + FFN 384→1536→384<br/>frozen weights + LoRA adapters, r=16, on every linear layer"]
  B --> C["CLS vector → pooler 384×384 + tanh<br/>frozen + LoRA"]
  C --> H["classifier head 384 → 10<br/>trained fully"]
  H --> P["softmax → class probabilities"]
```

1,343,242 of 34,707,092 parameters are trained (3.87%). The training loop uses a class-weighted cross-entropy, AdamW, linear warmup and decay, gradient accumulation (effective batch 32) and gradient clipping. It checkpoints every 200 steps and whenever the night guard asks it to stop, and resumes from the exact batch. `export` merges the adapters into the base weights, so serving runs a plain transformers model in safetensors.

## Results

All numbers below come from the runs on 23 Dec 2026, recorded in MLflow and in `logs/runs/`. The dataset snapshot `33b9ebc4…` has 78,276 papers created from 1 Sep 2026:

| Split | Papers | Created |
|---|---|---|
| Train | 66,723 | 1 Sep – 8 Dec |
| Val | 5,370 | 9 – 15 Dec |
| Test | 6,183 | 16 – 22 Dec |

Test split; 95% intervals from a 1,000-sample percentile bootstrap:

| Model | Accuracy | Macro-F1 [95% CI] | Weighted-F1 | Log loss | ROC-AUC |
|---|---|---|---|---|---|
| TF-IDF + logistic regression (v2, **champion**) | 0.760 | 0.767 [0.754, 0.778] | 0.757 | 0.682 | 0.966 |
| bge-small + LoRA, 20k papers, 1 epoch (v3) | 0.725 | 0.627 [0.613, 0.642] | 0.712 | 0.778 | 0.956 |
| same, class-weighted loss (v4) | 0.707 | 0.697 [0.684, 0.709] | 0.701 | 0.849 | 0.954 |

What the runs show:

- **The baseline wins for now.** The transformer runs are short (20,000 training papers, one epoch, 625 steps, about 11 minutes). `promote` rejected v4 on validation, macro-F1 0.7027 vs 0.7694. A full night (all data, two epochs) has not been run yet, so whether the transformer catches up is open.
- **Class weights fixed the minority-class collapse.** Without them `cs.IT` recall was 0.046; with them it is 0.867. The cost is lower precision on small classes and lower recall on `cs.AI` and `cs.LG`.
- **`cs.AI` is the hardest class** (baseline F1 0.51). The main confusions are with `cs.LG` and `cs.CL`. Authors pick the primary category themselves and often list several, so part of this is label noise.
- **Drift on the test week is small** (label PSI 0.012, text-length PSI 0.004). Live macro-F1 is 0.767 vs 0.769 on validation. χ² and KS are still "significant" at this sample size, which is why decisions use effect size (PSI) and live quality rather than p-values.

Cost on the laptop:

| Step | Measured |
|---|---|
| Baseline training + evaluation | 45 s, up to 1.5 GB RSS |
| Full harvest (91 pages, 117,867 records) | about 6 min |
| LoRA training on MPS (batch 16, 256 tokens) | 4.5 GB, 2.4 steps/s |
| Serving image | 603 MB |

Per-class tables and timings: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/), Python 3.13 (uv installs it). Docker is needed only for the container part.

```sh
make setup            # .venv with all extras + git hooks
make check            # ruff, mypy --strict, pytest
make smoke            # whole cycle on 4 pages and a tiny model (42 s flow in the recorded run)
```

The real pipeline, step by step:

```sh
make ingest           # harvest metadata (resumable, ~6 min for Sep-Dec 2026)
make build            # dataset snapshot + manifest
make train-baseline   # ~1 min
make train-transformer
make promote export monitor
make serve            # http://127.0.0.1:8000/docs
make mlflow-ui        # http://127.0.0.1:5000
```

Or as one Prefect flow: `make nightly-now`, or a shorter variant with `uv run --all-extras paper-triage --config reduced nightly --force`.

Container and dashboards:

```sh
make docker-build && make docker-up   # API :8000, Prometheus :9090, Grafana :3000
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"papers": [{"title": "...", "abstract": "at least 50 characters ..."}], "top_k": 3}'
```

Nightly schedule: `make schedule` installs a LaunchAgent for 01:00; `make unschedule` removes it. Read [docs/TRAINING.md](docs/TRAINING.md) first: the Mac has to be on power and awake (closed lid sleeps it unless sleep is disabled).

## Tooling and why

The choices follow an analysis of job postings for AI/ML engineering roles in Czechia; see [docs/JOB_MARKET.md](docs/JOB_MARKET.md) and [docs/TOOLS.md](docs/TOOLS.md).

| Concern | Tool |
|---|---|
| Environment, lockfile | uv, `pyproject.toml` with `pipeline` and `deep` extras |
| Quality | ruff (lint + format), mypy strict, pre-commit, pytest |
| Data | httpx, pandera, DuckDB, Parquet, SHA-256 snapshot manifests |
| Models | scikit-learn, PyTorch (MPS), transformers, peft (LoRA), safetensors |
| Tracking and registry | MLflow (SQLite backend, aliases) |
| Orchestration | Prefect, launchd |
| Serving and observability | FastAPI, Docker, Prometheus, Grafana |
| CI | GitHub Actions (lint, types, tests, image build) |
| Cloud (optional, not applied) | Terraform/OpenTofu for AWS: budget alert, S3, ECR, OIDC role |

## Repository layout

```
src/paper_triage/   ingest/ data/ models/ monitoring/ nightly/ serve/, train.py, registry.py, pipeline.py, cli.py
configs/            default.yaml, reduced.yaml, smoke.yaml
tests/              unit + end-to-end tests, fake OAI fixtures
scripts/            nightly.sh (lock, caffeinate, watchdog), schedule.sh (launchd)
docker/ deploy/     Dockerfile, Prometheus, Grafana, launchd template
infra/aws/          optional cloud layer (Terraform), not applied
analysis/ reports/  job-posting analysis: script and aggregated counts only
docs/               module docs and the PDF guide (docs/guide/paper-triage-guide.pdf)
```

## Limitations

- **Short history.** About four months of papers (Sep–Dec 2026). Labels are authors' own primary-category choices, which are noisy between `cs.AI`, `cs.LG` and `cs.CL`.
- **Single-label simplification.** Papers often have several categories; only the primary one is predicted.
- **Short transformer runs only.** The transformer results above are reduced runs; the full nightly configuration has not produced results yet.
- **Retrospective monitoring.** Live F1 is computed on the newest labelled week, not on real user traffic; the API has no users besides tests.
- **No cloud deployment.** The AWS layer is written and validated (`tofu validate`) but never applied, by design (no spending without approval).

## Documentation

- [docs/guide/paper-triage-guide.pdf](docs/guide/paper-triage-guide.pdf): textbook-style guide in Ukrainian covering theory and maths with worked examples, architecture, exercises and common mistakes.
- [docs/DATA.md](docs/DATA.md), [docs/TRAINING.md](docs/TRAINING.md), [docs/MLOPS.md](docs/MLOPS.md), [docs/CLOUD.md](docs/CLOUD.md), [docs/RESULTS.md](docs/RESULTS.md).

## Data and acknowledgement

Paper metadata comes from the arXiv OAI-PMH interface. arXiv metadata is released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Only metadata (title, abstract, categories, dates, license URL) is used; no PDFs or full texts are downloaded. This project is not affiliated with or endorsed by arXiv.

Thank you to arXiv for use of its open access interoperability.
