from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ml_core import settings
from ml_core.features import texts_from_frame


def build_pipeline():
    return Pipeline([
        ("text", FunctionTransformer(texts_from_frame)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=settings.TFIDF_MAX_FEATURES,
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                   random_state=settings.RANDOM_STATE)),
    ])
