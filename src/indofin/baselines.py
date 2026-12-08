"""Baseline: TF-IDF + logistic regression.

Word 1-2 grams + character 2-5 grams (character n-grams help with Indonesian
affixes like me-/di-/-kan), trained on the LLM-labeled train split, with the
regularization strength C picked on the val split.
"""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from indofin.config import LABELS, MODELS

TFIDF_PATH = MODELS / "tfidf_logreg.joblib"


def make_tfidf(C: float = 1.0) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return Pipeline([("tfidf", feats), ("clf", clf)])


def fit_tfidf(train, val, grid=(0.3, 1.0, 3.0, 10.0)) -> tuple[Pipeline, float]:
    """Pick C by val macro-F1, refit on train+val, save to models/."""
    scores = {}
    for C in grid:
        m = make_tfidf(C).fit(train.headline, train.label)
        scores[C] = f1_score(val.label, m.predict(val.headline), average="macro", labels=LABELS)
    best_C = max(scores, key=scores.get)
    X = np.concatenate([train.headline.values, val.headline.values])
    y = np.concatenate([train.label.values, val.label.values])
    model = make_tfidf(best_C).fit(X, y)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, TFIDF_PATH)
    return model, best_C
