# Дані

## Джерело й умови

- **arXiv OAI-PMH**, `https://oaipmh.arxiv.org/oai`, набір `cs` (Computer Science), формат `metadataPrefix=arXiv`.
- **Ліцензія метаданих:** CC0 1.0. Умови arXiv API (перевірено 23.12.2026, https://info.arxiv.org/help/api/tou.html): «You are free to use descriptive metadata about arXiv e-prints under the terms of the Creative Commons Universal (CC0 1.0)». Описові метадані включають назву, анотацію, авторів, ідентифікатори й категорії. Дозволено «retrieve, store, transform, and share» метадані.
- **Чого не робимо:** не завантажуємо PDF і тексти статей (на них CC0 не поширюється), не називаємо проєкт іменем arXiv і не натякаємо на підтримку з боку arXiv.
- **Ліміт:** не частіше одного запиту на 3 с, одне з'єднання. Харвестер чекає 3,5 с між запитами (`ingest.min_interval_s`), виконує `Retry-After` і має чесний User-Agent.
- **Подяка (вимога brand guidelines):** «Thank you to arXiv for use of its open access interoperability.» Цей текст є в README.

## Персональні дані

У XML є імена авторів і коментарі. Парсер (`src/paper_triage/ingest/parse.py`) **не зберігає** поля `authors`, `comments`, `journal-ref` і маскує e-mail в анотаціях як `[email]`. Схема `PAPERS` має `strict=True`, тож будь-яка зайва колонка (наприклад, `authors`) зупиняє збір. Це перевіряє тест `test_schema_rejects_unknown_columns`. Сирі XML-сторінки (у них автори є) лежать лише локально в `data/raw/` і в git не потрапляють.

Аналіз вакансій (`analysis/job_market.py`) читає копію бази Job Radar лише для читання й записує тільки агреговані числа: без текстів вакансій, назв компаній і контактів.

## Зони даних

| Зона | Шлях | Формат | Властивості |
|---|---|---|---|
| raw | `data/raw/oai/<harvest_id>/page-NNNNN.xml.gz` | оригінальні відповіді, gzip | незмінні, тільки додаються |
| стан | `data/raw/oai/state.json` | JSON | чекпоінт харвесту й high-water mark (`last_datestamp`) |
| interim | `data/interim/papers/<harvest_id>-NNNNN.parquet` | Parquet, схема `PAPERS` | одна сторінка = один файл |
| processed | `data/processed/dataset.parquet` + `dataset.json` | Parquet + маніфест | знімок для навчання, SHA-256 |

## Схеми (`src/paper_triage/data/schema.py`)

`PAPERS` (кожна сторінка під час збору):

| Колонка | Тип | Перевірка |
|---|---|---|
| `paper_id` | str | формат ідентифікатора arXiv (`2612.01234` або `cs/0101001`) |
| `datestamp`, `created`, `updated` | str | `YYYY-MM-DD`; `updated` може бути порожнім |
| `title`, `abstract` | str | непорожні |
| `primary_category` | str | `архів.КЛАС`, наприклад `cs.LG` |
| `categories` | str | список через пробіл |
| `license` | str | може бути порожнім |

`DATASET` (знімок для навчання): `paper_id` унікальний, `created` дата, `text` ≥ 50 символів, `label`, `split ∈ {train, val, test}`; кожен split існує й має більше одного класу.

## Як дані надходять

1. **Розклад:** arXiv оновлює OAI щоночі після оголошення нових статей (приблизно о 22:30 ET, неділя–четвер). Нічний запуск о 01:00 за Прагою бере нове.
2. **Інкрементальність:** перший харвест починається з `ingest.start_date`, наступні з `last_datestamp` попереднього (включно). Дублікати й нові версії статті прибирає SQL під час побудови датасету: лишається запис із найновішим `datestamp`.
3. **Переривання:** після кожної сторінки в `state.json` записується `resumptionToken`. Наступний запуск продовжує з нього, а прострочений токен (`badResumptionToken`) запускає харвест знову з того самого `from`.
4. **Валідація:** кожна сторінка проходить `PAPERS` перед записом в interim, знімок проходить `DATASET` перед записом у processed.
5. **Версіонування:** raw-зона незмінна. Знімок має SHA-256 у `dataset.json`, і цей хеш записується в кожен запуск MLflow (тег `dataset_sha256`, `mlflow.log_input`), а також у `meta.json` моделі. Так за моделлю завжди видно, на яких саме даних її навчено. Чекпоінти трансформера прив'язані до хешу даних і конфігурації (`run_key`).

## Побудова датасету (`src/paper_triage/data/dataset.py`)

- SQL у DuckDB: остання версія кожної статті → тільки `cs.*` → `created ≥ dataset.min_created` → анотація ≥ `min_abstract_chars`.
- **Розбиття за часом** за датою першої версії: останні `test_days` днів — test, `val_days` днів перед ними — val, решта — train. Модель завжди перевіряється на статтях, новіших за все, що вона бачила.
- **Класи** — `top_k_categories` найчастіших основних категорій, пораховані **лише на train**, щоб тест не впливав на вибір.

Реальний знімок 23.12.2026: 117 867 записів харвесту з 1.09 по 23.12 → 78 276 статей у 10 класах; train 66 723 (1.09–8.12), val 5 370 (9.12–15.12), test 6 183 (16.12–22.12).
