# Ticket Routing

[One-pager (PDF)](one-pager.pdf) · [Исходник](one-pager.md)

## Бизнес-задача

Сервис снимает с первой линии часть работы по сортировке обращений. По теме и тексту тикета модель выбирает один из шести отделов. При уверенности ниже 0,5 тикет уходит оператору (`manual_review`). Его решения используются для переобучения.

В демо к английским обращениям добавляются немецкие. После переобучения точность автоназначений выросла с **89,2% до 93,3%**, их доля снизилась с 21,4% до 19,8%, а Macro-F1 вырос с 0,4449 до 0,4688. Это один прогон на 4 289 отложенных тикетах.

## Запуск

Из корня проекта запустите Docker Compose.

```bash
docker compose up -d --build
```

Дождитесь ответа `200` от [проверки готовности](http://localhost:8000/health). В [интерфейсе оператора](http://localhost:8000) отправьте тестовый тикет, подтвердите или исправьте отдел и проверьте историю. Используйте только учебные данные.

| Что | Адрес |
|---|---|
| Интерфейс оператора | http://localhost:8000 |
| Airflow | http://localhost:8081 |
| Grafana | http://localhost:3001/d/support-routing |
| Swagger | http://localhost:8000/docs |
| Метрики Prometheus | http://localhost:8000/metrics |
| MLflow | http://localhost:5050 |
| Kafka UI | http://localhost:8080 |
| ClickHouse | http://localhost:8123, логин ml, пароль ml, база support |

В Airflow логин `admin`, пароль можно получить командой `docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt`.

### Пример запроса

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"subject": "Charged twice", "body": "I was charged twice for my subscription, please refund."}'
```

Обязательно только поле `body`. В ответе `queue` — прогноз, `confidence` — уверенность, `routed_to` — итоговый маршрут. Для отправки до 1 000 тикетов за раз используйте `POST /predict/batch`.

Для остановки выполните `docker compose down`. Флаг `-v` также удалит данные из томов.

## Архитектура

```mermaid
flowchart LR
    UI[Оператор] -->|REST| API[FastAPI]
    SIM[Симулятор] -->|tickets / feedback| K[Kafka]
    K -->|tickets| API
    API -->|predictions / feedback| K
    K -->|predictions / feedback| CH[(ClickHouse)]
    CH -->|История| API
    CH -->|Разметка и метрики| AF[Airflow]
    AF -->|Проверки и решения| CH
    AF -->|Кандидат| MF[MLflow]
    MF -->|champion| API
    AF -->|POST /model/reload| API
    CH --> G[Grafana]
```

Симулятор отправляет тикеты в Kafka и через 15 секунд возвращает разметку для части из них. Grafana показывает поток, долю автоназначений и их точность. [Схема ClickHouse](clickhouse/init/01_schema.sql) · [Метрики Prometheus](ml_service/app/metrics.py) · Логи в `logs/`.

## Данные и модели

[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) · CC BY-NC 4.0 · 28 587 тикетов. [Скрипт подготовки](data/prepare_dataset.py) объединяет 10 очередей в 6 отделов.

| Файл | Тикетов | Назначение |
|---|---:|---|
| `seed.parquet` | 7 289 | Первое обучение на английском |
| `stream.parquet` | 17 009 | Сначала 3 000 английских тикетов, затем смесь английских и немецких |
| `test.parquet` | 4 289 | Общий тест для всех моделей |

Все [модели](ml_core/model.py) используют TF-IDF по словам и парам слов. Их обучили на одном разбиении `seed` (80/20, `random_state=42`) и сравнили на `test` при пороге 0,5.

| Модель | Accuracy | Macro-F1 | Доля автоназначений | Точность автоназначений | Обучение |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | 62,7% | 0,4449 | 21,4% | 89,2% | 1,0 с |
| TF-IDF + CatBoost | 68,2% | 0,4013 | 71,3% | 75,4% | 29,3 с |
| TF-IDF + KNN | 67,7% | 0,4321 | 83,7% | 73,0% | 0,3 с |

Основная модель — логистическая регрессия (LogReg). CatBoost и KNN охватили больше тикетов, но точность автоназначений у обоих ниже требуемых 80%. KNN учитывает пять ближайших тикетов с весами по косинусному расстоянию.

Сравнить модели без смены `champion` можно локально или в запущенном контейнере.

```bash
uv run --frozen python -m scripts.compare_models
docker compose exec ml_service python -m scripts.compare_models
```

## Переобучение

В демо [Airflow](airflow/dags/ticket_routing_retrain.py) каждые две минуты проверяет последние 500 предсказаний. Для переобучения нужны 200 новых меток и хотя бы один сигнал — падение точности, рост доли ручного разбора, дрейф данных или возраст модели больше часа. [Условия](ml_core/retrain_policy.py) · [Пороги](ml_core/settings.py).

Новая версия заменяет `champion`, если точность автоназначений не ниже 80%, Macro-F1 падает не более чем на 0,005, а F1 любого отдела — не более чем на 0,1. Сервис обновляется без остановки. При ошибке загрузки остаётся прежняя модель.

Для планового обучения задайте `RETRAIN_MODEL` в `.env` перед запуском Compose. Доступны `logreg` (по умолчанию), `catboost` и `knn`. Текущую версию и алгоритм показывает [GET /model](http://localhost:8000/model).

```bash
docker compose exec ml_service python -m scripts.run_retrain_cycle --check
docker compose exec ml_service python -m scripts.run_retrain_cycle --model knn --force
```

`--check` только проверяет условия. `--model` выбирает алгоритм на один запуск. `--force` запускает обучение с проверкой качества кандидата. Не запускайте его одновременно с плановым обучением.

## Разработка

Для локальной работы нужны Python 3.12 и uv. Готовые данные уже в репозитории.

```bash
uv sync
uv run pytest
```
