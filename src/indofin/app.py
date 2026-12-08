"""Gradio demo.

    uv run python -m indofin.app        # then open http://127.0.0.1:7860

Tab 1: type a headline, see what each model predicts.
Tab 2: test-set results and figures.
"""

from __future__ import annotations

from functools import lru_cache

import gradio as gr
import pandas as pd

from indofin.baselines import TFIDF_PATH
from indofin.config import FIGURES, FINETUNED, LABELS, RESULTS

EXAMPLES = [
    "Meski IHSG Merah, Investor Asing Malah Borong 10 Saham Ini",
    "Duit Asing Keluar Rp71,24 M, Saham Bank-Tambang Banyak Dilepas",
    "BEI Buka Loker untuk Fresh Graduate, Simak Syarat dan Cara Daftarnya",
    "Laba Bank Jumbo Melonjak, Saham Perbankan Diburu Investor",
    "Rupiah Loyo, Tembus Rp16.500 per Dolar AS",
    "OJK Cabut Izin Usaha Perusahaan Asuransi Ini",
]


@lru_cache(maxsize=1)
def indobert():
    from indofin.predict import HFClassifier
    return HFClassifier(str(FINETUNED))


@lru_cache(maxsize=1)
def tfidf():
    import joblib
    return joblib.load(TFIDF_PATH) if TFIDF_PATH.exists() else None


def classify(text: str):
    text = (text or "").strip()
    if not text:
        return {}, pd.DataFrame()
    rows, probs = [], {}
    if FINETUNED.exists():
        p = indobert().predict_proba([text])[0]
        probs = {lab: float(v) for lab, v in zip(LABELS, p)}
        rows.append({"model": "IndoBERT fine-tuned (ours)", "prediction": max(probs, key=probs.get)})
    if tfidf() is not None:
        rows.append({"model": "TF-IDF + LR (baseline)", "prediction": tfidf().predict([text])[0]})
    return probs, pd.DataFrame(rows)


def _img(name):
    p = FIGURES / name
    return str(p) if p.exists() else None


def _metrics():
    p = RESULTS / "metrics.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame({"note": ["run indofin.evaluate first"]})


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Sentimen Berita Keuangan") as demo:
        gr.Markdown("# Sentimen Berita Keuangan Indonesia\n"
                    "IndoBERT fine-tuned on CNBC Indonesia market headlines.")
        with gr.Tab("Try a headline"):
            inp = gr.Textbox(label="Headline (Bahasa Indonesia)", lines=2)
            btn = gr.Button("Classify", variant="primary")
            with gr.Row():
                probs = gr.Label(label="IndoBERT confidence", num_top_classes=3)
                table = gr.Dataframe(label="Model predictions")
            gr.Examples(EXAMPLES, inputs=inp)
            btn.click(classify, inp, [probs, table])
            inp.submit(classify, inp, [probs, table])
        with gr.Tab("Results"):
            gr.Dataframe(_metrics(), label="Test set metrics")
            gr.Image(_img("model_comparison.png"), label="Model comparison")
            gr.Image(_img("confusion_matrices.png"), label="Confusion matrices")
            gr.Image(_img("training_curves.png"), label="Training curves")
    return demo


def main() -> None:
    build_app().launch()


if __name__ == "__main__":
    main()
