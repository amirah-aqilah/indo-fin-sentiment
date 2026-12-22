"""Run the IndoFin dashboard with uv run python -m indofin.app."""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from indofin.baselines import TFIDF_PATH
from indofin.config import DATA, FINETUNED, LABELS, RESULTS
from indofin.monitor import load_archive

WEB = Path(__file__).parent / "web"
MODELS = {"indobert_ft": "IndoBERT", "tfidf_logreg": "TF-IDF + LR"}
INFERENCE_LOCK = Lock()


@lru_cache(maxsize=1)
def indobert():
    from indofin.predict import HFClassifier
    return HFClassifier(str(FINETUNED))


@lru_cache(maxsize=1)
def tfidf():
    import joblib
    return joblib.load(TFIDF_PATH)


def available():
    return {
        "indobert_ft": (FINETUNED / "config.json").is_file()
        and any((FINETUNED / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")),
        "tfidf_logreg": TFIDF_PATH.is_file(),
    }


def classify(text: str) -> dict:
    text = text.strip()
    if not text:
        raise ValueError("Enter a headline or select an example.")
    output = {}
    with INFERENCE_LOCK:
        for key, ready in available().items():
            if not ready:
                continue
            try:
                model = indobert() if key == "indobert_ft" else tfidf()
                labels = LABELS if key == "indobert_ft" else model.classes_
                scores = dict(zip(labels, model.predict_proba([text])[0]))
                output[key] = {label: float(scores[label]) for label in LABELS}
            except (OSError, ValueError, RuntimeError, KeyError, ImportError, AttributeError):
                logging.exception("Prediction failed for %s", key)
    return output


def model_stats(data, key):
    gold, pred = data.label, data[f"pred_{key}"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, pred, labels=LABELS, zero_division=0
    )
    return {
        "name": MODELS[key], "key": key, "correct": int((gold == pred).sum()),
        "macro": float(f1.mean()), "f1": f1.tolist(), "precision": precision.tolist(),
        "recall": recall.tolist(), "matrix": confusion_matrix(gold, pred, labels=LABELS).tolist(),
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def dashboard_data():
    """Use one set of saved predictions for the scores, charts and individual rows."""
    splits = DATA / "splits"
    sizes = {s: len(pd.read_csv(splits / f"{s}.csv")) for s in ("train", "val")
             if (splits / f"{s}.csv").is_file()}
    history = FINETUNED / "history.json"
    result = {
        "live": available(), "labels": LABELS, "names": MODELS, "sizes": sizes,
        "history": read_json(history if history.exists() else RESULTS / "training_history.json"),
        "rows": [], "models": [], "interval": None,
        "archive": load_archive(DATA / "raw" / "cnbc_market_headlines.csv", RESULTS / "archive_scores.csv"),
    }
    path = RESULTS / "test_predictions.csv"
    if not path.is_file():
        return result
    data = pd.read_csv(path)
    if data.empty:
        return result
    if (splits / "test.csv").is_file():
        test = pd.read_csv(splits / "test.csv", usecols=["article_id", "published", "ai_label"])
        data = data.merge(test, how="left", on="article_id", validate="one_to_one")
    result["rows"] = json.loads(data.to_json(orient="records"))
    result["models"] = [model_stats(data, key) for key in MODELS]
    ci = read_json(RESULTS / "bootstrap_ci.json") or {}
    result["interval"] = ci.get("diff_indobert_minus_tfidf")
    return result


def export_scores(rows):
    """Embed scores only when the local model reproduces every saved prediction."""
    if not rows:
        return
    headlines = [row["headline"] for row in rows]
    for key, ready in available().items():
        if not ready:
            continue
        model = indobert() if key == "indobert_ft" else tfidf()
        labels = LABELS if key == "indobert_ft" else model.classes_
        for row, values in zip(rows, model.predict_proba(headlines), strict=True):
            scores = dict(zip(labels, map(float, values)))
            if max(scores, key=scores.get) != row[f"pred_{key}"]:
                raise ValueError(f"{key} predictions changed. Run python -m indofin.evaluate first.")
            row.setdefault("scores", {})[key] = scores


def page(offline=False):
    if (RESULTS / "study/FinBERT.json").exists():
        from indofin.demo import page as study_page
        return study_page(offline)
    report = RESULTS / "routing.json"
    if report.is_file():
        from indofin.routing import render
        return render(report)
    return sentiment_page(offline)


def sentiment_page(offline=False):
    payload = dashboard_data()
    if offline:
        export_scores(payload["rows"])
        payload["live"] = {}
    # Escape '<' so a scraped headline cannot close the JSON script element.
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    template = (WEB / "index.html").read_text(encoding="utf-8")
    scripts = "\n".join((WEB / name).read_text(encoding="utf-8")
                        for name in ("brief.js", "dashboard.js"))
    return (template.replace("/*STYLE*/", (WEB / "style.css").read_text(encoding="utf-8"))
            .replace("/*SCRIPT*/", scripts)
            .replace("/*DATA*/", data))


class Headline(BaseModel):
    text: str = Field(min_length=1, max_length=500)


def build_app():
    server = FastAPI(title="IndoFin")

    @server.get("/", response_class=HTMLResponse)
    def home():
        return HTMLResponse(page(), headers={"Cache-Control": "no-store"})

    @server.get("/sentiment", response_class=HTMLResponse)
    def sentiment():
        return sentiment_page()

    @server.get("/label", response_class=HTMLResponse)
    def label():
        from indofin.routing import label_form
        return label_form()

    @server.post("/predict")
    def predict(item: Headline):
        from indofin.demo import predict as predict_study
        if not item.text.strip():
            raise HTTPException(422, "Enter a headline.")
        with INFERENCE_LOCK:
            return predict_study(item.text)

    @server.post("/analyze")
    def analyze(item: Headline):
        if not item.text.strip():
            raise HTTPException(422, "Enter a headline.")
        scores = classify(item.text)
        if not scores:
            raise HTTPException(503, "No models available. Check the model files and restart.")
        return scores

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write a self-contained HTML report and exit")
    args = parser.parse_args()
    if args.export:
        html = page(offline=True)
        with args.export.open("x", encoding="utf-8") as file:
            file.write(html)
        return
    app = build_app()
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7860)


if __name__ == "__main__":
    main()
