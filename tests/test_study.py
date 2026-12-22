import json
import numpy as np
import pandas as pd
import pytest
from bs4 import BeautifulSoup

from indofin import study as st
from indofin.audit import audit, read_review
from indofin.demo import page, saved
from indofin.routing import label_form


def test_data_and_blind_order():
    df, sectors = st.load_frame()
    assert len(sectors) == 9 and df.topic.nunique() == 12
    assert df.source.value_counts().to_dict() == {"ANTARA":900, "CNBC Indonesia":100}
    assert df.headline.str.strip().str.casefold().is_unique
    assert (df.source.eq("CNBC Indonesia") == df.original.ne("")).all()
    test = df.loc[df.split == "test"].sort_values("position")
    assert list(test.position) == list(range(100))
    assert set(test.source) == {"ANTARA"}
    items = json.loads(BeautifulSoup(label_form(), "html.parser").find(id="items").string)
    assert items == [{"article_id": r.id,"headline": r.headline} for r in test.itertuples()]


def test_all_scores_and_decisions():
    result = audit()
    frame, sectors = st.load_frame()
    for name, record in saved().items():
        assert set(record["predictions"]) == set(frame.id)
        assert max(record["history"], key=lambda s:s["objective"]) == record["best"]
        assert result[name]["scores"] == record["metrics"]["all"]
        for label in ("sector","risk"):
            mat = lambda group: np.asarray(record["metrics"][group][label]["matrix"])
            assert np.array_equal(mat("all"), mat("random") + mat("enriched"))
    assert result["multiple"] == 7


def test_csv_review_and_guardrails(tmp_path):
    frame, sectors = st.load_frame()
    test = frame[frame.split == "test"]
    path = tmp_path/"fixture.csv"
    rows = pd.DataFrame(dict(article_id=test.id, sector=test.sector, risk="No clear risk"))
    rows.loc[rows.index[0],"risk"] = "Liquidity|Market"
    rows.iloc[::-1].to_csv(path, index=False)
    labels = read_review(path, test, sectors)
    assert labels.risks.iloc[0] == ["Liquidity","Market"]
    assert labels.risks.iloc[1] == []
    for bad in (rows.iloc[1:],rows.assign(risk="Credit|Credit"),rows.assign(article_id="a"),
                rows.assign(risk="Market|No clear risk")):
        bad.to_csv(path, index=False)
        with pytest.raises(ValueError):
            read_review(path, test, sectors)


def test_export():
    dom = BeautifulSoup(page(offline=True), "html.parser")
    assert not dom.select("script[src],link[rel=stylesheet]")
    payload = json.loads(dom.find(id="data").string)
    assert payload["offline"] and len(payload["rows"]) == 1000
    assert all(dom.find(id=a["href"][1:]) for a in dom.select("nav a"))
    assert len(payload["results"]) == 3


def test_torch_logistic_probabilities_and_checkpoint():
    import torch
    from indofin.demo import assets

    torch.set_num_threads(4)
    features, model = assets("TF-IDF")
    df, sectors = st.load_frame()
    test = df.loc[df.split == "test"]
    p, q = model.probabilities(features.transform(test.headline))
    assert np.allclose(p.sum(1), 1)
    assert np.all((q >= 0) & (q <= 1))
    saved_linear = saved()["TF-IDF"]
    for key, sector, risks in zip(test.id, p.argmax(1), q >= saved_linear["best"]["threshold"]):
        assert [sectors[sector], list(np.array(st.RISKS)[risks])] == saved_linear["predictions"][key]


def test_linear_training_matches_reference():
    import torch
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression
    from indofin.linear import LinearModel, sparse_tensor

    torch.set_num_threads(2)
    x = csr_matrix(np.random.default_rng(42).normal(size=(30, 5)))
    y = np.arange(30) % 3
    risks = np.column_stack([np.arange(30) % k == 0 for k in [4, 7]]).astype(int)
    model = LinearModel(5, 3, 2).fit(sparse_tensor(x), (y, risks), 2)
    p, q = model.probabilities(x)

    def control(target):
        return LogisticRegression(C=2, class_weight="balanced").fit(x, target).predict_proba(x)

    np.testing.assert_allclose(p, control(y), atol=1e-6)
    for j in range(2):
        np.testing.assert_allclose(q[:, j], control(risks[:, j])[:, 1], atol=1e-6)


def test_frozen_encoder_control():
    import torch
    frame, sectors = st.load_frame()
    test = frame[frame.split == "test"]
    record = json.loads((st.OUT/"FrozenFinBERT.json").read_text())
    selected = max(record["history"], key=lambda row: row["objective"])
    assert record["best"] == selected
    assert len(record["history"]) == len(saved()["FinBERT"]["history"])
    sec, risk = zip(*(record["predictions"][i] for i in test.id))
    actual = st.labels(test.assign(sector=list(sec), risks=list(risk)), sectors)
    assert st.report(st.labels(test, sectors), actual, sectors) == record["metrics"]["all"]
    heads = torch.load(st.OUT/"FrozenFinBERT.pt", map_location="cpu", weights_only=True)
    assert set(heads) == {"sector.weight", "sector.bias", "risk.weight", "risk.bias"}
