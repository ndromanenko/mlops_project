from ml_core import cycle, storage
from ml_core.logger_config import get_logger, setup_logger

log = get_logger("bootstrap")

if __name__ == "__main__":
    setup_logger()
    result = cycle.train_and_select(storage.get_client(), "bootstrap", "logreg")
    if result["result"] == "skipped":
        log.info("Champion уже есть, пропускаю")
    elif result["result"] != "published":
        raise RuntimeError("Начальная модель не прошла проверку качества")
