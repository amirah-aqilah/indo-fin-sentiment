"""Evaluate every model on the human-labeled gold test set.

    uv run python -m indofin.evaluate

Compares: lexicon, TF-IDF+LR, an off-the-shelf Indonesian sentiment model
(trained on IndoNLU SmSA reviews, never fine-tuned on finance), every
fine-tuned run in models/, and the LLM labels themselves (the "teacher" the
fine-tuned models learn from, so a rough ceiling).

Writes results/metrics.csv, results/test_predictions.csv,
results/errors_<best model>.csv and figures in results/figures/.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from indofin.baselines import LexiconClassifier, fit_tfidf
from indofin.config import DATA, FIGURES, LABELS, MODELS, RESULTS, ensure_dirs

SPLITS = DATA / "splits"
OFFSHELF_DEFAULT = "w11wo/indonesian-roberta-base-sentiment-classifier"


def metrics_row(name: str, y_true, y_pred) -> dict:
    f1s = f1_score(y_true, y_pred, labels=LABELS, average=None)
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro"),
        **{f"f1_{l}": f for l, f in zip(LABELS, f1s)},
        "kappa_vs_human": cohen_kappa_score(y_true, y_pred),
    }


def finetuned_runs() -> list:
    if not MODELS.exists():
        return []
    return sorted(d for d in MODELS.iterdir() if (d / "config.json").exists() and (d / "run_config.json").exists())


def plot_confusions(test: pd.DataFrame, preds: dict, path) -> None:
    n = len(preds)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows), squeeze=False)
    for ax, (name, p) in zip(axes.flat, preds.items()):
        cm = confusion_matrix(test.label, p, labels=LABELS, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.6 else "black", fontsize=9)
        ax.set_xticks(range(3), [l[:3] for l in LABELS])
        ax.set_yticks(range(3), [l[:3] for l in LABELS])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("human label")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on gold test set (row-normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bars(metrics: pd.DataFrame, path) -> None:
    m = metrics.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(m) + 1.2))
    colors = ["#9aa5b1" if n in ("lexicon", "tfidf_logreg", "offshelf_smsa") else
              "#c9a227" if n == "llm_labels" else "#2b6cb0" for n in m.model]
    ax.barh(m.model, m.macro_f1, color=colors)
    for y, v in enumerate(m.macro_f1):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("macro-F1 on human-labeled test set")
    ax.set_title("Model comparison")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#9aa5b1", label="baseline"), Patch(color="#2b6cb0", label="fine-tuned"),
                       Patch(color="#c9a227", label="LLM labels (teacher)")],
              loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_histories(runs, path) -> None:
    hist = {r.name: json.loads((r / "history.json").read_text()) for r in runs if (r / "history.json").exists()}
    if not hist:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, h in hist.items():
        ep = [x["epoch"] for x in h]
        line, = a1.plot(ep, [x["train_loss"] for x in h], "--", alpha=0.7)
        a1.plot(ep, [x["val_loss"] for x in h], "-", color=line.get_color(), label=name)
        a2.plot(ep, [x["val_macro_f1"] for x in h], "-o", color=line.get_color(), label=name)
    a1.set_title("loss (dashed = train, solid = val)")
    a2.set_title("val macro-F1")
    for a in (a1, a2):
        a.set_xlabel("epoch")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_data_size(metrics: pd.DataFrame, runs, path) -> None:
    pts = []
    for r in runs:
        cfg = json.loads((r / "run_config.json").read_text())
        if cfg.get("freeze_encoder") or not (r.name.startswith("indobert_frac") or r.name == "indobert_ft"):
            continue
        row = metrics[metrics.model == r.name]
        if len(row):
            pts.append((cfg["n_train"], float(row.macro_f1.iloc[0])))
    if len(pts) < 2:
        return
    pts.sort()
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(*zip(*pts), "-o", color="#2b6cb0", label="IndoBERT fine-tuned")
    for name, style in (("tfidf_logreg", ":"), ("lexicon", "--")):
        row = metrics[metrics.model == name]
        if len(row):
            ax.axhline(float(row.macro_f1.iloc[0]), ls=style, color="grey", label=name)
    ax.set_xlabel("number of LLM-labeled training headlines")
    ax.set_ylabel("test macro-F1")
    ax.set_title("How much labeled data does fine-tuning need?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offshelf-model", default=OFFSHELF_DEFAULT)
    p.add_argument("--skip-offshelf", action="store_true")
    args = p.parse_args()
    ensure_dirs()

    train = pd.read_csv(SPLITS / "train.csv")
    val = pd.read_csv(SPLITS / "val.csv")
    test = pd.read_csv(SPLITS / "test.csv", dtype={"article_id": str})
    preds: dict[str, list] = {}

    preds["lexicon"] = LexiconClassifier().predict(test.headline)
    tfidf, info = fit_tfidf(train, val)
    print(f"TF-IDF best C={info['best_C']}")
    preds["tfidf_logreg"] = list(tfidf.predict(test.headline))

    if not args.skip_offshelf:
        try:
            from indofin.predict import HFClassifier
            preds["offshelf_smsa"] = HFClassifier(args.offshelf_model).predict(test.headline)
        except Exception as e:  # network / model issues shouldn't kill the run
            print(f"skipping off-the-shelf model: {e}")

    runs = finetuned_runs()
    if runs:
        from indofin.predict import HFClassifier
        for r in runs:
            print(f"predicting with {r.name}")
            preds[r.name] = HFClassifier(str(r)).predict(test.headline)

    preds["llm_labels"] = list(test.llm_label)

    metrics = pd.DataFrame([metrics_row(n, test.label, p) for n, p in preds.items()])
    metrics = metrics.sort_values("macro_f1", ascending=False).round(4)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    print("\n" + metrics.to_string(index=False))

    out = test[["article_id", "headline", "label"]].copy()
    for n, p in preds.items():
        out[f"pred_{n}"] = p
    out.to_csv(RESULTS / "test_predictions.csv", index=False)

    dl = metrics[metrics.model.isin([r.name for r in runs])]
    if len(dl):
        best = dl.iloc[0].model
        err = out[out[f"pred_{best}"] != out.label][["headline", "label", f"pred_{best}", "pred_llm_labels"]]
        err.to_csv(RESULTS / f"errors_{best}.csv", index=False)
        print(f"\n{len(err)} errors for best fine-tuned model ({best}) -> results/errors_{best}.csv")

    plot_bars(metrics, FIGURES / "macro_f1_comparison.png")
    plot_confusions(test, {k: v for k, v in preds.items() if k != "llm_labels"}, FIGURES / "confusion_matrices.png")
    plot_histories(runs, FIGURES / "training_curves.png")
    plot_data_size(metrics, runs, FIGURES / "data_size_curve.png")
    print(f"figures -> {FIGURES}")


if __name__ == "__main__":
    main()
