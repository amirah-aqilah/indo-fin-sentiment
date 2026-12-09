"""Evaluate all models on the held-out test set.

    uv run python -m indofin.evaluate

Models compared on the 100 hand-labeled test headlines:
  tfidf_logreg   TF-IDF + logistic regression (baseline)
  indobert_ft    IndoBERT fine-tuned on the 350 AI-labeled training headlines
Metrics: macro-F1, accuracy, confusion matrix.

Writes results/metrics.csv, results/test_predictions.csv,
results/errors_indobert_ft.csv and figures in results/figures/.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from indofin.baselines import fit_tfidf
from indofin.config import DATA, FIGURES, FINETUNED, LABELS, RESULTS, ensure_dirs

SPLITS = DATA / "splits"
NICE = {"tfidf_logreg": "TF-IDF + LR", "indobert_ft": "IndoBERT fine-tuned"}


def metrics_row(name, y_true, y_pred) -> dict:
    f1s = f1_score(y_true, y_pred, labels=LABELS, average=None)
    return {"model": name, "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro"),
            **{f"f1_{l}": f for l, f in zip(LABELS, f1s)}}


def plot_bars(metrics: pd.DataFrame, path, ci: dict | None = None, ceiling: float | None = None) -> None:
    m = metrics.sort_values("macro_f1")
    color = {"tfidf_logreg": "#9aa5b1", "indobert_ft": "#2b6cb0"}
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.barh([NICE[n] for n in m.model], m.macro_f1, color=[color[n] for n in m.model])
    for y, (n, v) in enumerate(zip(m.model, m.macro_f1)):
        if ci and n in ci:
            lo, hi = ci[n]
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color="black", capsize=4, lw=1)
            ax.text(hi + 0.015, y, f"{v:.3f}", va="center", fontsize=9)
        else:
            ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9)
    handles = [Patch(color="#9aa5b1", label="baseline"), Patch(color="#2b6cb0", label="IndoBERT")]
    if ceiling is not None:
        ax.axvline(ceiling, ls="--", color="#c9a227", lw=1.5)
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], ls="--", color="#c9a227", label=f"AI training labels vs mine ({ceiling:.2f})"))
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("macro-F1 on 100 hand-labeled test headlines")
    ax.set_title("Model comparison")
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=8, frameon=False)
    if ci:
        ax.set_title("Model comparison (error bars: 95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bootstrap(test, preds: dict, n: int = 5000, seed: int = 0) -> dict:
    """95% bootstrap CIs for macro-F1 (test set is only 100 headlines, so this matters)."""
    rng = np.random.default_rng(seed)
    y = test.label.to_numpy()
    P = {k: np.asarray(v) for k, v in preds.items()}
    draws = {k: [] for k in P}
    diff = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        s = {k: f1_score(y[i], p[i], labels=LABELS, average="macro") for k, p in P.items()}
        for k in P:
            draws[k].append(s[k])
        if "indobert_ft" in s and "tfidf_logreg" in s:
            diff.append(s["indobert_ft"] - s["tfidf_logreg"])
    out = {k: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] for k, v in draws.items()}
    if diff:
        out["diff_indobert_minus_tfidf"] = [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])]
        out["p_indobert_better"] = round(float(np.mean(np.array(diff) > 0)), 3)
    return out


def plot_confusions(test, preds: dict, path) -> None:
    fig, axes = plt.subplots(1, len(preds), figsize=(3.7 * len(preds), 3.5), squeeze=False)
    for ax, (name, p) in zip(axes[0], preds.items()):
        cm = confusion_matrix(test.label, p, labels=LABELS, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.6 else "black", fontsize=9)
        ax.set_xticks(range(3), [l[:3] for l in LABELS])
        ax.set_yticks(range(3), [l[:3] for l in LABELS])
        ax.set_title(NICE[name].replace("\n", " "), fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true label")
    fig.suptitle("Confusion matrices (rows sum to 1)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training(path) -> None:
    hist_file = FINETUNED / "history.json"
    if not hist_file.exists():
        return
    h = json.loads(hist_file.read_text())
    ep = [x["epoch"] for x in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    a1.plot(ep, [x["train_loss"] for x in h], "-o", label="train")
    a1.plot(ep, [x["val_loss"] for x in h], "-o", label="validation")
    a1.set_title("Loss")
    a1.legend()
    a2.plot(ep, [x["val_macro_f1"] for x in h], "-o", color="#2b6cb0")
    a2.set_title("Validation macro-F1")
    for a in (a1, a2):
        a.set_xlabel("epoch")
        a.set_xticks(ep)
    fig.suptitle("IndoBERT fine-tuning")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    train = pd.read_csv(SPLITS / "train.csv")
    val = pd.read_csv(SPLITS / "val.csv")
    test = pd.read_csv(SPLITS / "test.csv", dtype={"article_id": str})
    preds: dict[str, list] = {}

    tfidf, best_C = fit_tfidf(train, val)
    print(f"TF-IDF best C={best_C}")
    preds["tfidf_logreg"] = list(tfidf.predict(test.headline))

    if FINETUNED.exists():
        from indofin.predict import HFClassifier
        preds["indobert_ft"] = HFClassifier(str(FINETUNED)).predict(test.headline)

    metrics = pd.DataFrame([metrics_row(n, test.label, p) for n, p in preds.items()])
    metrics = metrics.sort_values("macro_f1", ascending=False).round(4)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    print("\n" + metrics.to_string(index=False))

    out = test[["article_id", "headline", "label"]].copy()
    for n, p in preds.items():
        out[f"pred_{n}"] = p
    out.to_csv(RESULTS / "test_predictions.csv", index=False)
    if "indobert_ft" in preds:
        err = out[out.pred_indobert_ft != out.label]
        err.to_csv(RESULTS / "errors_indobert_ft.csv", index=False)
        print(f"\n{len(err)} IndoBERT errors -> results/errors_indobert_ft.csv")

    ci = bootstrap(test, preds)
    (RESULTS / "bootstrap_ci.json").write_text(json.dumps(ci, indent=2))
    print("\n95% bootstrap CIs (macro-F1):", json.dumps(ci))
    ceiling = None
    if "ai_label" in test.columns and test.ai_label.notna().all():
        ceiling = f1_score(test.label, test.ai_label, labels=LABELS, average="macro")
        print(f"AI training labels vs human labels, macro-F1: {ceiling:.3f}")
    plot_bars(metrics, FIGURES / "model_comparison.png", ci, ceiling)
    plot_confusions(test, preds, FIGURES / "confusion_matrices.png")
    plot_training(FIGURES / "training_curves.png")
    print(f"figures -> {FIGURES}")


if __name__ == "__main__":
    main()
