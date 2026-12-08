"""Offline smoke test: trains a tiny random BERT for one epoch on fake data.

Doesn't download anything, so it checks the training loop / saving / loading
without needing Hugging Face access.
"""

import pandas as pd
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from indofin.baselines import LexiconClassifier
from indofin.predict import HFClassifier
from indofin.train import build_parser, train


def _tiny_model(path):
    words = "ihsg naik turun saham asing jual beli rupiah melemah menguat laba rugi bank jadwal dividen".split()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (path / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32, num_labels=3)
    BertForSequenceClassification(cfg).save_pretrained(path)
    tok.save_pretrained(path)


def _fake_split(n):
    rows = [("ihsg naik asing beli", "positive"), ("rupiah melemah saham turun", "negative"),
            ("jadwal dividen bank", "neutral")]
    return pd.DataFrame([{"headline": rows[i % 3][0], "label": rows[i % 3][1]} for i in range(n)])


def test_train_and_predict(tmp_path):
    base = tmp_path / "tiny"
    base.mkdir()
    _tiny_model(base)
    _fake_split(60).to_csv(tmp_path / "train.csv", index=False)
    _fake_split(15).to_csv(tmp_path / "val.csv", index=False)
    out = tmp_path / "run"
    args = build_parser().parse_args([
        "--model-name", str(base), "--train", str(tmp_path / "train.csv"), "--val", str(tmp_path / "val.csv"),
        "--epochs", "2", "--lr", "1e-3", "--batch-size", "8", "--out", str(out),
    ])
    cfg = train(args)
    assert (out / "history.json").exists()
    assert 0.0 <= cfg["best_val_macro_f1"] <= 1.0
    clf = HFClassifier(str(out))
    probs = clf.predict_proba(["ihsg naik", "rupiah melemah"])
    assert probs.shape == (2, 3)


def test_freeze_encoder(tmp_path):
    base = tmp_path / "tiny"
    base.mkdir()
    _tiny_model(base)
    _fake_split(30).to_csv(tmp_path / "train.csv", index=False)
    _fake_split(9).to_csv(tmp_path / "val.csv", index=False)
    args = build_parser().parse_args([
        "--model-name", str(base), "--train", str(tmp_path / "train.csv"), "--val", str(tmp_path / "val.csv"),
        "--epochs", "1", "--freeze-encoder", "--out", str(tmp_path / "frozen"),
    ])
    cfg = train(args)
    assert cfg["n_trainable_params"] < 100  # only the 16x3 classifier + bias


def test_lexicon():
    preds = LexiconClassifier().predict([
        "IHSG Menguat, Asing Net Buy Rp1 T", "Saham Tambang Anjlok, Asing Kabur", "Jadwal RUPS Pekan Ini",
    ])
    assert preds == ["positive", "negative", "neutral"]
