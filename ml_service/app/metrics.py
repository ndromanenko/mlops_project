from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("ticket_requests_total", "Обращения на классификацию", ["source"])
PREDICTIONS = Counter("ticket_predictions_total", "Предсказанный отдел", ["queue", "model_version"])
ROUTED = Counter("ticket_routed_total", "auto или manual_review", ["route", "model_version"])
CONFIDENCE = Histogram("ticket_confidence", "Уверенность модели", ["model_version"],
                       buckets=[i / 20 for i in range(21)])
LATENCY = Histogram("ticket_inference_seconds", "Время инференса", ["source"])
ERRORS = Counter("ticket_errors_total", "Ошибки обработки", ["source"])
MODEL_ACTIVE = Gauge("ticket_model_active", "Текущая версия модели", ["version"])
MODEL_LOADED_AT = Gauge("ticket_model_loaded_timestamp_seconds", "Время загрузки модели")
MODEL_RELOADS = Counter("ticket_model_reloads_total", "Подмены модели", ["result"])
