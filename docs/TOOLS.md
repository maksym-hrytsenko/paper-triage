# Вибір інструментів

Інструменти обрано за аналізом вакансій (`docs/JOB_MARKET.md`, 23.12.2026) з урахуванням одного ноутбука на 16 ГБ.

| Задача | Інструмент | Чому | Альтернативи |
|---|---|---|---|
| Мова | Python 3.13 | 42–54% вакансій, найчастіша вимога | — |
| Залежності й середовище | uv + `uv.lock` | відтворюване середовище однією командою, швидко; extras `pipeline`, `deep` | Poetry, pip-tools |
| Якість коду | ruff (lint + format), mypy strict, pre-commit | тести 25–33% вакансій, CI/CD 23–40%: показати інженерну культуру | black + flake8 |
| Тести | pytest, pytest-cov | стандарт; фікстури без мережі | — |
| SQL | DuckDB | SQL у 26% вакансій; SQL просто над Parquet, без сервера | Postgres, SQLite |
| Перевірка даних | pandera | data quality 7%; схеми як код, легкий | Great Expectations |
| Версіонування даних | незмінна raw-зона + SHA-256 знімка в MLflow | DVC згадано в 0,7% вакансій; хеш знімка й MLflow дають ту саму простежуваність без окремого сховища | DVC, lakeFS |
| Трекінг і реєстр моделей | MLflow (SQLite backend) | найчастіший трекер у вакансіях (4%); реєстр з аліасами | W&B (0,7%) |
| Оркестрація | Prefect 3 | працює як звичайний Python-процес без постійного сервера: підходить для нічного запуску на ноутбуці | Airflow (5,2% вакансій) потребує планувальника, вебсервера й бази постійно; ті самі поняття (DAG, задачі, ретраї) пояснено в посібнику |
| ML | scikit-learn; PyTorch + transformers + peft | sklearn 5–27%, PyTorch 8–20% у «цікавить»; LoRA вміщує донавчання в 16 ГБ | TensorFlow (4,7%) |
| Сервінг | FastAPI + uvicorn | API 33–47%; типізовані схеми pydantic | Flask, BentoML |
| Контейнери | Docker (multi-stage, non-root), docker compose | Docker 16–40%, Kubernetes 16–21% (образ готовий для K8s) | — |
| CI/CD | GitHub Actions | CI/CD 23–67%; ruff, mypy, pytest, збірка образу | GitLab CI (3,8%) |
| Моніторинг | prometheus-client, Prometheus, Grafana; власний модуль дрейфу | моніторинг 24–53%; формули дрейфу прозорі й пояснені в посібнику | Evidently (дрейф 1,9%) |
| Хмара (опційно) | AWS + Terraform | AWS 22%, Azure 22,5% (майже порівну); AWS уже в плані навчання (P3); Terraform 6–18% | Azure + Bicep |
| Нічний запуск | launchd + caffeinate + Ajar | рідні засоби macOS, без sudo | cron (не переживає сон) |
