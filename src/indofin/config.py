"""Shared paths and label definitions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
LABELS_DIR = DATA / "labels"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

HEADLINES_CSV = RAW / "cnbc_market_headlines.csv"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
# score used for the sentiment index
LABEL_SCORE = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}

DEFAULT_BASE_MODEL = "indobenchmark/indobert-base-p1"
SEED = 42


def ensure_dirs() -> None:
    for d in (RAW, LABELS_DIR, MODELS, RESULTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
