import os
from pathlib import Path

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT = "ticket-routing"
MODEL_NAME = "ticket-classifier"
CHAMPION_ALIAS = "champion"

KAFKA_BROKERS = os.getenv("KAFKA_BROKERS", "kafka:9092")
TICKETS_TOPIC = "tickets"
PREDICTIONS_TOPIC = "predictions"
FEEDBACK_TOPIC = "feedback"

CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "clickhouse")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", 8123))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "ml")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "ml")
CLICKHOUSE_DB = os.getenv("CLICKHOUSE_DB", "support")

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
SEED_PATH = DATA_DIR / "seed.parquet"
STREAM_PATH = DATA_DIR / "stream.parquet"
TEST_PATH = DATA_DIR / "test.parquet"
RANDOM_STATE = 42

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
MANUAL_REVIEW = "manual_review"
VAL_SIZE = 0.2
TFIDF_MAX_FEATURES = 50_000
RETRAIN_MODEL = os.getenv("RETRAIN_MODEL", "auto")
TRAIN_MAX_ROWS = 50_000

# критерии переобучения
MIN_NEW_LABELS = int(os.getenv("MIN_NEW_LABELS", 500))
MONITOR_WINDOW = int(os.getenv("MONITOR_WINDOW", 1000))
MIN_WINDOW = 200
ACCURACY_DROP_TOLERANCE = 0.05
MANUAL_SHARE_MARGIN = 0.10
PSI_MAX = 0.2
OOV_SHARE_MAX = 0.40
NEW_LANGUAGE_SHARE_MAX = 0.10
MAX_MODEL_AGE_HOURS = float(os.getenv("MAX_MODEL_AGE_HOURS", 24 * 7))

# правило публикации
PROMOTE_MIN_F1_GAIN = 0.005
PROMOTE_MAX_CLASS_F1_DROP = 0.10
PROMOTE_MIN_AUTO_ACCURACY = 0.80
PROMOTE_MAX_COVERAGE_DROP = float(os.getenv("PROMOTE_MAX_COVERAGE_DROP", 0))
if not 0 <= PROMOTE_MAX_COVERAGE_DROP <= 1:
    raise ValueError("PROMOTE_MAX_COVERAGE_DROP должен быть от 0 до 1")
