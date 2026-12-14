from ml_core import registry, storage
from ml_core.evaluate import compare_and_promote
from ml_core.logger_config import get_logger, setup_logger
from ml_core.train import build_training_frame, train_candidate

log = get_logger("bootstrap")

if __name__ == "__main__":
    setup_logger()
    if registry.champion_version():
        log.info("Champion уже есть, пропускаю")
    else:
        candidate = train_candidate(build_training_frame(), "bootstrap")
        compare_and_promote(candidate["version"], storage.get_client())
