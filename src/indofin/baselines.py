"""Non-deep-learning baselines.

1. LexiconClassifier: counts hand-written Indonesian finance words
   (e.g. "menguat", "anjlok"). No training. This is roughly what a
   dictionary-based monitoring setup does.
2. TF-IDF + logistic regression: word 1-2 grams + character 2-5 grams,
   trained on the LLM-labeled train split, C tuned on val.
"""

from __future__ import annotations

import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from indofin.config import LABELS, MODELS

# Phrases are matched before single words so "net sell" isn't missed.
POSITIVE = {
    "naik", "menguat", "melesat", "melonjak", "meroket", "terbang", "menghijau", "hijau",
    "rebound", "pulih", "bangkit", "tumbuh", "bertumbuh", "untung", "laba", "cuan", "rekor",
    "surplus", "borong", "memborong", "akumulasi", "positif", "optimis", "optimistis",
    "perkasa", "ekspansi", "kinclong", "moncer", "cerah", "ngegas", "tancap", "lonjakan",
    "kenaikan", "penguatan", "dividen", "buyback", "masuk", "inflow", "tertinggi",
    "net buy", "zona hijau", "all time high", "ath", "beli", "diburu", "bullish",
}
NEGATIVE = {
    "turun", "melemah", "anjlok", "ambruk", "ambles", "amblas", "longsor", "merosot", "jatuh",
    "terjun", "terkoreksi", "koreksi", "tertekan", "lesu", "loyo", "memerah", "merah", "rugi",
    "kerugian", "boncos", "defisit", "krisis", "resesi", "gagal", "bangkrut", "pailit", "phk",
    "kabur", "keluar", "outflow", "jual", "dilepas", "buang", "negatif", "pesimis", "waspada",
    "suspensi", "suspend", "delisting", "gugatan", "digugat", "korupsi", "kasus", "sanksi",
    "penurunan", "pelemahan", "terendah", "net sell", "zona merah", "bearish", "terpuruk",
    "babak belur", "rontok", "kebakaran", "gagal bayar", "tekor", "susut", "lemah",
}
_PHRASES = sorted([w for w in POSITIVE | NEGATIVE if " " in w], key=len, reverse=True)
_TOKEN_RE = re.compile(r"[a-z]+")


def _features(text: str) -> tuple[int, int]:
    t = text.lower()
    pos = neg = 0
    for ph in _PHRASES:
        if ph in t:
            pos += ph in POSITIVE
            neg += ph in NEGATIVE
            t = t.replace(ph, " ")
    for tok in _TOKEN_RE.findall(t):
        pos += tok in POSITIVE
        neg += tok in NEGATIVE
    return pos, neg


class LexiconClassifier:
    name = "lexicon"

    def predict(self, texts) -> list[str]:
        out = []
        for t in texts:
            pos, neg = _features(t)
            out.append("positive" if pos > neg else "negative" if neg > pos else "neutral")
        return out


def make_tfidf(C: float = 1.0) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return Pipeline([("tfidf", feats), ("clf", clf)])


def fit_tfidf(train, val, grid=(0.3, 1.0, 3.0, 10.0)) -> tuple[Pipeline, dict]:
    """Pick C by val macro-F1, then refit on train+val."""
    scores = {}
    for C in grid:
        m = make_tfidf(C).fit(train.headline, train.label)
        scores[C] = f1_score(val.label, m.predict(val.headline), average="macro", labels=LABELS)
    best_C = max(scores, key=scores.get)
    both = np.concatenate([train.headline.values, val.headline.values])
    y = np.concatenate([train.label.values, val.label.values])
    model = make_tfidf(best_C).fit(both, y)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS / "tfidf_logreg.joblib")
    return model, {"best_C": best_C, "val_macro_f1_by_C": scores}
