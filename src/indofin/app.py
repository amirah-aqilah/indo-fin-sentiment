"""Gradio demo.

    uv run python -m indofin.app        # then open http://127.0.0.1:7860

Tab 1: type a headline, see what each model predicts.
Tab 2: test-set results and figures.
Tab 3: search predictions and compare errors.
"""

from __future__ import annotations

import logging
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


MODEL_NAMES = {"indobert_ft": "IndoBERT", "tfidf_logreg": "TF-IDF + LR"}
VIEWS = ["All headlines", "IndoBERT errors", "Baseline errors", "Models disagree", "Both wrong"]
CSS = """
.gradio-container {max-width:1080px!important;margin:auto;padding:24px 16px!important}
#mast {background:#102d36;color:white;padding:26px;border-radius:14px}
#mast small {color:#92e3ce;font-weight:700;letter-spacing:.14em}
#mast h1 {font:normal clamp(28px,4vw,46px)/1.15 Georgia,serif;color:white;margin:14px 0}
#mast p {color:#d2e4e8;margin:0}
#analyze {background:#07685e;color:white;border:0}
#analyze:hover {background:#05534b}
.scores {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:16px}
.score {border:1px solid #82999966;border-radius:12px;padding:18px}
.score strong {display:block;font-size:24px;margin:6px 0}
.track {height:8px;border-radius:8px;background:#80989830;overflow:hidden}
.track div {height:100%;background:#119887}
.track .negative {background:#cf604b}
.track .neutral {background:#778ba6}
.score b,.score strong {font-variant-numeric:tabular-nums}
.score h3 {margin:0 0 14px;font-size:19px}
.score small {display:block;margin-top:22px;letter-spacing:.09em;font-weight:600}
@media(max-width:620px){
  #mast {padding:18px}
  .scores {grid-template-columns:1fr}
  .score {padding:14px}
}
.stat {display:flex;justify-content:space-between;margin:12px 0 5px}
"""


def meter(label, value):
    return (f'<div class="stat"><span>{label}</span><b>{value:.1%}</b></div>'
            f'<div class="track"><div class="{label.lower()}" style="width:{value:.3%}"></div></div>')


def classify(text: str):
    text = (text or "").strip()
    if not text:
        return "Enter a headline or select an example."
    cards = []
    for key, name in MODEL_NAMES.items():
        try:
            if key == "indobert_ft":
                if not (FINETUNED / "config.json").is_file():
                    continue
                model, labels = indobert(), LABELS
            else:
                model = tfidf()
                if model is None:
                    continue
                labels = model.classes_
            scores = dict(zip(labels, model.predict_proba([text])[0]))
            winner = max(scores, key=scores.get)
            bars = "".join(meter(label.title(), scores[label]) for label in LABELS)
            cards.append(f'<section class="score">{name}<strong>{winner.title()}</strong>{bars}</section>')
        except (OSError, ValueError, RuntimeError, KeyError, ImportError):
            logging.exception("Prediction failed for %s", name)
            cards.append(f'<section class="score">{name} unavailable. Check the model files.</section>')
    if not cards:
        return "No trained models found. Run bash run.sh or explore the saved test results."
    return '<div class="scores">' + "".join(cards) + "</div>"


def summary():
    path = RESULTS / "metrics.csv"
    if not path.exists():
        return "Run python -m indofin.evaluate to generate test metrics."
    cards = []
    for row in pd.read_csv(path).itertuples():
        if row.model in MODEL_NAMES:
            breakdown = "".join(
                meter(label.title(), getattr(row, f"f1_{label}")) for label in LABELS
            )
            cards.append(
                f'<section class="score"><h3>{MODEL_NAMES[row.model]}</h3>'
                f'{meter("Macro F1", row.macro_f1)}{meter("Accuracy", row.accuracy)}'
                f'<small>F1 BY SENTIMENT</small>{breakdown}</section>'
            )
    return '<div class="scores">' + "".join(cards) + "</div>"


def explore(view, query, sentiment="All labels"):
    path = RESULTS / "test_predictions.csv"
    if not path.exists():
        return "Run python -m indofin.evaluate to generate predictions.", pd.DataFrame()
    data = pd.read_csv(path)
    bert, base = data.pred_indobert_ft, data.pred_tfidf_logreg
    mask = data.headline.str.contains(query.strip(), case=False, regex=False, na=False)
    if view == VIEWS[1]:
        mask &= bert != data.label
    elif view == VIEWS[2]:
        mask &= base != data.label
    elif view == VIEWS[3]:
        mask &= bert != base
    elif view == VIEWS[4]:
        mask &= (bert != data.label) & (base != data.label)
    if sentiment != "All labels":
        mask &= data.label == sentiment
    rows = data.loc[mask, ["headline", "label", "pred_indobert_ft", "pred_tfidf_logreg"]]
    rows.columns = ["Headline", "Human label", "IndoBERT", "TF-IDF + LR"]
    return f"{len(rows)} of {len(data)} headlines", rows


def build_app() -> gr.Blocks:
    live = (FINETUNED / "config.json").is_file() or TFIDF_PATH.is_file()
    style = {"css": CSS} if int(gr.__version__.split(".")[0]) < 6 else {}
    with gr.Blocks(title="IndoFin | Market sentiment", **style) as demo:
        gr.HTML('<header id="mast"><small>INDOFIN &nbsp; / &nbsp; CNBC INDONESIA</small>'
                '<h1>Market sentiment</h1><p>Compare how two models interpret Indonesian '
                'financial headlines from an investor’s perspective.</p></header>')
        with gr.Tabs(selected="live" if live else "results"):
            with gr.Tab("Analyze a headline", id="live"):
                if not live:
                    gr.Markdown("Live analysis needs trained models. Run `bash run.sh` and restart the app.")
                inp = gr.Textbox(label="Headline in Bahasa Indonesia", lines=2,
                                 placeholder=EXAMPLES[0], interactive=live)
                btn = gr.Button("Analyze sentiment", elem_id="analyze", interactive=live)
                output = gr.HTML()
                gr.Markdown("Each bar shows the model’s estimated probability for a sentiment label.")
                if live:
                    gr.Examples(EXAMPLES, inputs=inp, label="Choose an example")
                btn.click(classify, inp, output)
                inp.submit(classify, inp, output)
                inp.change(lambda: "", outputs=output)
            with gr.Tab("Test results", id="results"):
                gr.Markdown("### Performance on manually labeled headlines")
                gr.HTML(summary())
                gr.Markdown("Macro F1 gives equal weight to negative, neutral and positive headlines.")
                for name, title in [("model_comparison", "Scores by sentiment"),
                                    ("confusion_matrices", "Prediction errors"),
                                    ("training_curves", "Training history")]:
                    path = FIGURES / f"{name}.png"
                    if path.exists():
                        with gr.Accordion(title, open=False):
                            gr.Image(str(path), interactive=False, show_label=False)
            with gr.Tab("Explore predictions", id="explore"):
                gr.Markdown("### Review individual headlines")
                with gr.Row():
                    view = gr.Dropdown(VIEWS, value=VIEWS[0], label="Show")
                    sentiment = gr.Dropdown(["All labels", *LABELS], value="All labels", label="Human label")
                    query = gr.Textbox(label="Search headlines", placeholder="IHSG, rupiah, OJK")
                count, rows = explore(VIEWS[0], "")
                status = gr.Markdown(count if rows.size else "No saved predictions. Run `python -m indofin.evaluate`.")
                table = gr.Dataframe(rows, interactive=False, wrap=True)
                for field in (view, query, sentiment):
                    field.change(explore, [view, query, sentiment], [status, table], trigger_mode="always_last")
    return demo


def main() -> None:
    app = build_app()
    if int(gr.__version__.split(".")[0]) >= 6:
        app.launch(css=CSS)
    else:
        app.launch()


if __name__ == "__main__":
    main()
