import json

import pandas as pd

from ml_core import settings
from ml_core.evaluate import score_model, select_best
from ml_core.model import MODEL_TYPES
from ml_core.train import build_training_frame, fit_pipeline, split_training_frame


def compare_models():
    train_df, val_df = split_training_frame(build_training_frame())
    test_df = pd.read_parquet(settings.TEST_PATH)

    models = {}
    for model_type in MODEL_TYPES:
        pipeline, fit_seconds = fit_pipeline(train_df, model_type)
        models[model_type] = {
            "fit_seconds": fit_seconds,
            "features": len(pipeline.named_steps["tfidf"].vocabulary_),
            "validation": score_model(pipeline, val_df),
            "test": score_model(pipeline, test_df),
        }

    scores = {name: metrics["validation"] for name, metrics in models.items() if name != "logreg"}
    winner, promotions = select_best(scores, models["logreg"]["validation"])

    return {
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "random_state": settings.RANDOM_STATE,
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        "models": models,
        "simulated_winner": winner or "logreg",
        "simulated_promotions": promotions,
        # совместимость с первым отчётом по CatBoost
        "simulated_promotion": promotions["catboost"],
    }


if __name__ == "__main__":
    print(json.dumps(compare_models(), ensure_ascii=False, indent=2))
