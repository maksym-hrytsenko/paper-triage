# MLOps-цикл: трекінг, реєстр, оркестрація, CI/CD, сервінг, моніторинг

## Відстеження експериментів (MLflow)

- Сховище: `mlflow.db` (SQLite) у корені проєкту, артефакти в `mlruns/`. Перегляд: `make mlflow-ui` → http://127.0.0.1:5000.
- Кожен запуск `train_model` пише: теги (`model_kind`, `dataset_sha256`, `config_name`, машина, Python), усі параметри конфігурації, вхідний датасет (`mlflow.log_input`), `dataset.json`, стан машини (живлення, температура), криву навчання (`train_loss`, `lr` за кроками), метрики `val_*` і `test_*` з бутстреп-інтервалами, звіти `reports/*_report.json` (по класах і матриця помилок), модель.

## Реєстр моделей

- Модель реєструється як `paper-triage-classifier`, кожна нова версія отримує аліас `challenger`.
- `promote` оцінює кандидатів і поточного `champion` на **поточному** val (не на старих числах: дані змінюються щоночі). Чемпіон змінюється, лише якщо новий кращий на `registry.min_improvement` (0,002 macro-F1).
- Тест не бере участі у виборі моделі: на ньому лише звітуємо.
- Формат моделі — бандл (`models/bundle.py`): `meta.json` + `model.joblib` або `hf/`. Його обгортає pyfunc (`registry.BundleModel`), тож працює й `mlflow models serve`.

## Оркестрація (Prefect)

`pipeline.py: nightly_flow` — задачі `ingest` (2 ретраї, таймаут 3 год), `dataset`, `train` (для кожної моделі), `promote`, `export`, `monitor`. Prefect запускає тимчасовий локальний сервер на час флоу (`PREFECT_HOME=.prefect`); історію запусків показує `make prefect-ui`.

Поняття збігаються з Airflow: флоу ≈ DAG, task ≈ operator, retries, timeouts, розклад (тут launchd, бо ноутбук засинає і постійний планувальник не допомагає).

## CI/CD (GitHub Actions, `.github/workflows/ci.yml`)

1. `quality`: `uv sync --all-extras --frozen` (на Linux torch лише для CPU, див. `pyproject.toml`), ruff, mypy, pytest з покриттям (усі тести офлайн, крім LoRA-тесту, який один раз завантажує модель на 17 МБ).
2. `docker`: збірка образу сервінгу (без публікації).

CD у хмару — частина опційного AWS-шару (`docs/CLOUD.md`): роль GitHub OIDC для пушу в ECR уже описана в Terraform.

## Сервінг

```sh
make export && make serve                       # http://127.0.0.1:8000/docs
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"papers":[{"title":"...","abstract":"..."}],"top_k":3}'
docker compose up --build -d                    # API + Prometheus (:9090) + Grafana (:3000)
```

Ендпоінти: `POST /predict`, `GET /health`, `GET /model` (версія, дані, тестові метрики), `GET /metrics`.

## Моніторинг

- **Сервіс** (Prometheus): `paper_triage_requests_total{status}`, `paper_triage_predict_seconds` (гістограма), `paper_triage_predicted_total{label}`, `paper_triage_confidence`, `paper_triage_model_info`. Дашборд Grafana: `deploy/grafana/dashboards/paper-triage.json`.
- **Дані й модель** (`monitoring/drift.py`, щоночі): PSI і χ² для розподілу тем (prior shift), PSI і KS для довжини тексту, частка слів поза словником (OOV), PSI розподілу передбачень, **справжній macro-F1 чемпіона на статтях останнього тижня** проти його val-F1 під час навчання. Пороги: PSI 0,1 (warn) і 0,25 (alert), падіння F1 > 0,03 (alert). Результат у `artifacts/monitoring/drift-YYYY-MM-DD.{json,md}` і `drift.prom` (для textfile collector).
- Реакція на alert зараз — щонічне перенавчання й чесне порівняння з чемпіоном. Автоматичні тригери позапланового перенавчання не робилися.
