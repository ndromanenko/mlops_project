import pandas as pd
import pytest

from ml_core import settings
from ml_core.model import build_pipeline


@pytest.fixture(scope="session")
def seed_sample() -> pd.DataFrame:
    seed = pd.read_parquet(settings.SEED_PATH)
    return seed.groupby("queue").head(80).reset_index(drop=True)


@pytest.fixture(scope="session")
def tiny_pipeline(seed_sample):
    pipeline = build_pipeline()
    pipeline.fit(seed_sample[["subject", "body"]], seed_sample["queue"])
    return pipeline
