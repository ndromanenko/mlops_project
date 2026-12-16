import numpy as np
from catboost import CatBoostClassifier
from sklearn import config_context
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ml_core import settings
from ml_core.features import texts_from_frame

MODEL_TYPES = ("logreg", "catboost", "knn")


class TicketKNN(KNeighborsClassifier):
    def predict_proba(self, X):
        # считаем расстояния частями, чтобы не держать всю матрицу в памяти
        with config_context(working_memory=64):
            proba = super().predict_proba(X)
        # у пустого TF-IDF все соседи равноудалены
        empty = np.asarray(X.sum(axis=1)).ravel() == 0
        proba[empty] = 1 / len(self.classes_)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]


def build_pipeline(model_type="logreg"):
    if model_type == "logreg":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced",
                                 random_state=settings.RANDOM_STATE)
    elif model_type == "catboost":
        clf = CatBoostClassifier(loss_function="MultiClass", auto_class_weights="SqrtBalanced",
                                 iterations=500, depth=5, learning_rate=0.2, l2_leaf_reg=1,
                                 rsm=0.08, border_count=8, random_seed=settings.RANDOM_STATE,
                                 thread_count=4, verbose=False, allow_writing_files=False)
    elif model_type == "knn":
        clf = TicketKNN(n_neighbors=5, metric="cosine", weights="distance", algorithm="brute")
    else:
        raise ValueError(f"Unknown model: {model_type}. Expected one of {MODEL_TYPES}")

    return Pipeline([
        ("text", FunctionTransformer(texts_from_frame)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=settings.TFIDF_MAX_FEATURES,
                                  min_df=2, sublinear_tf=True)),
        ("clf", clf),
    ])
