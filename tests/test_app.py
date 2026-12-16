import json
from types import SimpleNamespace

import pandas as pd
import pytest
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient

from indofin import app


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "TFIDF_PATH", tmp_path / "baseline")
    monkeypatch.setattr(app, "FINETUNED", tmp_path)
    monkeypatch.setattr(app, "RESULTS", tmp_path)
    monkeypatch.setattr(app, "DATA", tmp_path)
    return TestClient(app.build_app())


def test_missing_weights(offline):
    assert offline.get("/").status_code == 200
    for text in ["", "  ", "x"*501]:
        assert offline.post("/analyze", json={"text": text}).status_code == 422
    assert offline.post("/analyze", json={"text": "IHSG naik"}).status_code == 503
    assert app.dashboard_data()["rows"] == []


def test_model_probability_order(offline, monkeypatch):
    app.TFIDF_PATH.touch()
    model = SimpleNamespace(classes_=["neutral", "positive", "negative"],
                            predict_proba=lambda texts: [[.1, .7, .2]])
    monkeypatch.setattr(app, "tfidf", lambda: model)
    response = offline.post("/analyze", json={"text": "IHSG naik"})
    assert response.json() == {"tfidf_logreg": {"positive": .7, "negative": .2, "neutral": .1}}
    with pytest.raises(ValueError, match="predictions changed"):
        app.export_scores([{"headline": "IHSG naik", "pred_tfidf_logreg": "negative"}])


def test_scraped_text_cannot_end_script(offline):
    headline = "</script><script>alert(1)</script>"
    pd.DataFrame({
        "article_id": [1], "headline": [headline], "label": ["negative"],
        "pred_indobert_ft": ["neutral"], "pred_tfidf_logreg": ["negative"],
    }).to_csv(app.RESULTS / "test_predictions.csv", index=False)
    soup = BeautifulSoup(offline.get("/").text, "html.parser")
    assert len(soup.find_all("script")) == 2
    payload = json.loads(soup.find(id="data").string)
    assert payload["rows"][0]["headline"] == headline
    assert payload["models"][0]["matrix"][0][1] == 1


def test_charts_match_saved_evaluation():
    data = app.dashboard_data()
    metrics = pd.read_csv(app.RESULTS / "metrics.csv").set_index("model")
    for model in data["models"]:
        scores = metrics.loc[model["key"]]
        assert model["macro"] == pytest.approx(scores.macro_f1, abs=.00005)
        assert model["correct"] / len(data["rows"]) == pytest.approx(scores.accuracy, abs=.00005)
        for i, label in enumerate(data["labels"]):
            assert model["f1"][i] == pytest.approx(scores["f1_"+label], abs=.00005)
            assert sum(model["matrix"][i]) == sum(r["label"] == label for r in data["rows"])


def test_export_without_weights(offline):
    soup = BeautifulSoup(app.page(offline=True), "html.parser")
    assert not json.loads(soup.find(id="data").string)["live"]
    assert not soup.select("script[src], link[rel=stylesheet]")
    assert all(soup.find(id=a["href"][1:]) for a in soup.select("nav a"))
