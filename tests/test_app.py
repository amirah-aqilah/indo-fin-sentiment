import pandas as pd

from indofin import app


def test_explorer(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "RESULTS", tmp_path)
    assert app.explore(app.VIEWS[0], "")[1].empty
    pd.DataFrame({
        "headline": ["IHSG naik", "Rupiah Rp16.500", "OJK"],
        "label": ["positive", "negative", "neutral"],
        "pred_indobert_ft": ["neutral", "negative", "neutral"],
        "pred_tfidf_logreg": ["neutral", "positive", "neutral"],
    }).to_csv(tmp_path / "test_predictions.csv", index=False)
    assert [len(app.explore(v, "")[1]) for v in app.VIEWS] == [3, 1, 2, 1, 1]
    assert app.explore("Models disagree", "rp16.")[1].Headline.tolist() == ["Rupiah Rp16.500"]
    assert app.explore("All headlines", ".")[0] == "1 of 3 headlines"


def test_missing_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "FINETUNED", tmp_path)
    monkeypatch.setattr(app, "tfidf", lambda: None)
    assert "Enter a headline" in app.classify(" ")
    assert "No trained models" in app.classify("IHSG naik")


def test_combined_filters(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "RESULTS", tmp_path)
    pd.DataFrame({
        "headline": ["IHSG naik", "IHSG turun", "Bank naik"],
        "label": ["positive", "negative", "positive"],
        "pred_indobert_ft": ["neutral"] * 3,
        "pred_tfidf_logreg": ["negative", "positive", "neutral"],
    }).to_csv(tmp_path / "test_predictions.csv", index=False)
    count, rows = app.explore("Both wrong", "ihsg", "positive")
    assert count == "1 of 3 headlines"
    assert rows.Headline.tolist() == ["IHSG naik"]


def test_comparison_order_and_units(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "RESULTS", tmp_path)
    (tmp_path / "metrics.csv").write_text(
        "model,accuracy,macro_f1,f1_negative,f1_neutral,f1_positive\n"
        "tfidf_logreg,.63,.6304,.68,.58,.63\n"
        "indobert_ft,.64,.6429,.63,.62,.68\n"
    )
    html = app.summary()
    assert html.index("IndoBERT") < html.index("TF-IDF")
    assert "<td>0.643</td><td>0.630</td>" in html
    assert "<td>64.0%</td><td>63.0%</td>" in html
    assert html.count('scope="row"') == 5
