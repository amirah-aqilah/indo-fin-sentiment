"""Gradio demo.

    uv run python -m indofin.app        # then open http://127.0.0.1:7860

Tabs: classify one headline (all models side by side), classify a CSV of
headlines, model comparison results, and the sentiment index vs IHSG.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd

from indofin.baselines import LexiconClassifier
from indofin.config import FIGURES, LABELS, MODELS, RESULTS

EXAMPLES = [
    "Meski IHSG Merah, Investor Asing Malah Borong 10 Saham Ini",
    "Duit Asing Keluar Rp71,24 M, Saham Bank-Tambang Banyak Dilepas",
    "BEI Buka Loker untuk Fresh Graduate, Simak Syarat dan Cara Daftarnya",
    "Laba Bank Jumbo Melonjak, Saham Perbankan Diburu Investor",
    "Rupiah Loyo, Tembus Rp16.500 per Dolar AS",
    "OJK Cabut Izin Usaha Perusahaan Asuransi Ini",
]


@lru_cache(maxsize=1)
def finetuned(model_dir: str):
    from indofin.predict import HFClassifier
    return HFClassifier(model_dir)


@lru_cache(maxsize=1)
def tfidf():
    import joblib
    p = MODELS / "tfidf_logreg.joblib"
    return joblib.load(p) if p.exists() else None


def classify(text: str, model_dir: str):
    text = (text or "").strip()
    if not text:
        return {}, pd.DataFrame()
    rows = [{"model": "lexicon", "prediction": LexiconClassifier().predict([text])[0]}]
    tf = tfidf()
    if tf is not None:
        rows.append({"model": "TF-IDF + LR", "prediction": tf.predict([text])[0]})
    probs = {}
    if Path(model_dir).exists():
        p = finetuned(model_dir).predict_proba([text])[0]
        probs = {lab: float(v) for lab, v in zip(LABELS, p)}
        rows.append({"model": "IndoBERT fine-tuned", "prediction": max(probs, key=probs.get)})
    return probs, pd.DataFrame(rows)


def classify_csv(file, model_dir: str):
    df = pd.read_csv(file.name if hasattr(file, "name") else file)
    col = "headline" if "headline" in df.columns else df.columns[0]
    probs = finetuned(model_dir).predict_proba(df[col].astype(str))
    for i, lab in enumerate(LABELS):
        df[f"p_{lab}"] = probs[:, i].round(4)
    df["prediction"] = [LABELS[i] for i in probs.argmax(1)]
    out = RESULTS / "app_batch_predictions.csv"
    df.to_csv(out, index=False)
    summary = df["prediction"].value_counts().rename_axis("label").reset_index(name="count")
    return df.head(50), summary, str(out)


def _img(name: str):
    p = FIGURES / name
    return str(p) if p.exists() else None


def _csv(name: str) -> pd.DataFrame:
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame({"note": [f"run the pipeline to create results/{name}"]})


def build_app(model_dir: str) -> gr.Blocks:
    with gr.Blocks(title="Indonesian Financial News Sentiment") as demo:
        gr.Markdown(
            "# Sentimen Berita Keuangan Indonesia\n"
            "IndoBERT fine-tuned on CNBC Indonesia market headlines (LLM-labeled, evaluated on a human-labeled set)."
        )
        with gr.Tab("Classify a headline"):
            inp = gr.Textbox(label="Headline (Bahasa Indonesia)", lines=2)
            btn = gr.Button("Classify", variant="primary")
            with gr.Row():
                probs = gr.Label(label="IndoBERT probabilities", num_top_classes=3)
                table = gr.Dataframe(label="All models")
            gr.Examples(EXAMPLES, inputs=inp)
            btn.click(lambda t: classify(t, model_dir), inp, [probs, table])
            inp.submit(lambda t: classify(t, model_dir), inp, [probs, table])
        with gr.Tab("Classify a CSV"):
            gr.Markdown("Upload a CSV with a `headline` column (or headlines in the first column).")
            f = gr.File(file_types=[".csv"])
            go = gr.Button("Run", variant="primary")
            with gr.Row():
                preview = gr.Dataframe(label="Predictions (first 50 rows)")
                summ = gr.Dataframe(label="Label counts")
            dl = gr.File(label="Download all predictions")
            go.click(lambda x: classify_csv(x, model_dir), f, [preview, summ, dl])
        with gr.Tab("Model comparison"):
            gr.Dataframe(_csv("metrics.csv"), label="Gold test set metrics")
            with gr.Row():
                gr.Image(_img("macro_f1_comparison.png"), label="Macro-F1")
                gr.Image(_img("data_size_curve.png"), label="Learning curve")
            gr.Image(_img("confusion_matrices.png"), label="Confusion matrices")
            gr.Image(_img("training_curves.png"), label="Training curves")
        with gr.Tab("Sentiment index vs IHSG"):
            gr.Image(_img("sentiment_vs_ihsg.png"), label="Daily index")
            gr.Image(_img("sentiment_return_scatter.png"), label="Sentiment vs returns")
            gr.Dataframe(_csv("granger.csv"), label="Granger causality (p < 0.05 = predictive)")
    return demo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(MODELS / "indobert_ft"))
    p.add_argument("--share", action="store_true", help="public gradio.live link")
    args = p.parse_args()
    build_app(args.model).launch(share=args.share)


if __name__ == "__main__":
    main()
