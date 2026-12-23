# Архітектура

```mermaid
flowchart LR
  A[arXiv OAI-PMH<br/>CC0 metadata] -->|ingest: 1 req / 3.5 s,<br/>resumption token| B[(raw zone<br/>XML.gz, immutable)]
  B --> C[parse + pandera<br/>PAPERS schema]
  C --> D[(interim zone<br/>Parquet)]
  D -->|DuckDB SQL: latest version,<br/>time split, classes on train| E[(dataset snapshot<br/>Parquet + SHA-256)]
  E --> F1[baseline<br/>TF-IDF + LogReg]
  E --> F2[transformer<br/>bge-small + LoRA, MPS]
  F1 & F2 -->|params, metrics,<br/>dataset digest| G[(MLflow tracking<br/>+ model registry)]
  G -->|challenger vs champion<br/>on current val| H{promote}
  H -->|alias champion| I[export bundle]
  I --> J[FastAPI /predict<br/>Docker]
  J -->|/metrics| K[Prometheus + Grafana]
  I --> L[drift report<br/>PSI, chi², KS, live F1]
  subgraph Prefect nightly flow - launchd 01:00, caffeinate, Guard
    A
    E
    F1
    F2
    H
    L
  end
```

## Модулі

| Модуль | Файл | Що робить |
|---|---|---|
| Конфігурація | `src/paper_triage/config.py`, `configs/*.yaml` | типізовані налаштування (pydantic); `default.yaml` + перевизначення (`smoke`, `reduced`) |
| Збір | `ingest/oai.py`, `ingest/parse.py` | ввічливий клієнт OAI-PMH, чекпоінт, парсинг без персональних даних |
| Контракти даних | `data/schema.py` | схеми pandera `PAPERS` і `DATASET` |
| Датасет | `data/dataset.py` | SQL-знімок, розбиття за часом, маніфест із хешем |
| Моделі | `models/baseline.py`, `models/transformer.py`, `models/bundle.py` | TF-IDF + логістична регресія; LoRA-трансформер із чекпоінтами; формат бандла для сервінгу |
| Оцінювання | `evaluate.py` | accuracy, macro-P/R/F1, log loss, ROC-AUC, бутстреп-інтервали, матриця помилок |
| Навчання | `train.py` | один запуск MLflow: параметри, дані, метрики, артефакти, реєстрація |
| Реєстр | `registry.py` | аліаси `challenger`/`champion`, порівняння на поточному val, експорт |
| Моніторинг | `monitoring/drift.py` | PSI, χ², KS, OOV, живий macro-F1; JSON, Markdown, формат Prometheus |
| Сервінг | `serve/app.py`, `docker/Dockerfile`, `docker-compose.yml` | FastAPI, метрики Prometheus, образ без root |
| Оркестрація | `pipeline.py` | Prefect-флоу нічного циклу з ретраями й таймаутами |
| Нічний запуск | `nightly/guard.py`, `scripts/nightly.sh`, `scripts/schedule.sh`, `deploy/launchd/` | вікно, живлення, температура, сон, ліміт часу, сигнали, launchd |
| Хмара (опційно) | `infra/aws/` | Terraform: бюджет, S3, ECR, OIDC-роль для CI, App Runner вимкнено |
| Аналіз вакансій | `analysis/job_market.py`, `reports/job_market/` | частоти вимог у вакансіях Job Radar |

## Потік однієї ночі

1. launchd о 01:00 запускає `scripts/nightly.sh`: блокування від другого екземпляра, `caffeinate -ims`, сторожовий таймер (SIGTERM через 330 хв, потім SIGKILL).
2. `paper-triage nightly` (Prefect-флоу): перевірка вікна 00:30–07:00 і живлення; попередження, якщо кришка закрита, а Ajar вимкнено.
3. `ingest` → `build` → `train baseline` → `train transformer` (Guard кожну хвилину перевіряє час, живлення й температуру; за потреби зберігає чекпоінт і завершує роботу, а наступна ніч продовжує).
4. `promote`: найкращий новий кандидат на поточному val проти чемпіона на тому самому val; чемпіон змінюється, лише якщо новий кращий щонайменше на `registry.min_improvement`.
5. `export` чемпіона в `artifacts/serving/champion` і звіт моніторингу в `artifacts/monitoring/`.
6. Підсумок у `logs/runs/nightly-*.json`, повний лог у `logs/nightly/*.log`.
