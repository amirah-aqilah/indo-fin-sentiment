from datetime import date, timedelta

import pandas as pd

from indofin import app
from indofin.monitor import load_archive, mentions
from indofin.score_archive import text_key


def test_keyword_boundaries_and_multiple_mentions():
    assert set(mentions("BBRI dan BBCA, kredit dan likuiditas")) == {
        "BRI", "BCA", "Credit", "Liquidity", "Banking"
    }
    assert mentions("Bank Indonesia, BRINS, Polisinya") == []


def test_edition_window_and_missing_scores(tmp_path):
    source = tmp_path / "source.csv"
    scores = tmp_path / "scores.csv"
    start = date(2026, 1, 1)
    rows = [dict(article_id=i, published=f"{start+timedelta(days=i)}T12:00:00",
                 headline=f"Berita {i}", url="javascript:alert(1)") for i in range(36)]
    pd.DataFrame([dict(rows[1], headline="Berita 0"), *rows]).to_csv(source, index=False)
    pd.DataFrame([dict(text_key=text_key("Berita 0"), bert="positive", baseline="negative")]
                 ).to_csv(scores, index=False)
    archive = load_archive(source, scores)
    assert archive["editions"] == ["2026-02-05"]
    assert len(archive["days"]) == 35
    assert "2026-02-05" not in archive["days"]
    assert archive["days"]["2026-01-01"][0]["bert"] == "positive"
    second = archive["days"]["2026-01-02"]
    assert len(second) == 1 and second[0]["url"] is None and second[0]["bert"] is None
    pd.DataFrame(rows[1:]).to_csv(source, index=False)
    assert load_archive(source, scores) is None


def test_archive_matches_evaluation():
    payload = app.dashboard_data()
    articles = {r["title"]: r for day in payload["archive"]["days"].values() for r in day}
    assert all(r["bert"] and r["baseline"] for r in articles.values())
    scores = pd.read_csv(app.RESULTS / "archive_scores.csv").set_index("text_key")
    # Check even the partial final day, which is scored but not published.
    for row in payload["rows"]:
        match = scores.loc[text_key(row["headline"])]
        assert match.bert == row["pred_indobert_ft"]
        assert match.baseline == row["pred_tfidf_logreg"]
