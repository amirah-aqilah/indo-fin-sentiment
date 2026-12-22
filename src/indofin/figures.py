"""Draw report figures from the current run. Never infer values from a screenshot."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from indofin.demo import saved
from indofin.study import OUT

RED = "#b21027"
INK = "#242932"
SLATE = "#667180"
COLORS = [INK, SLATE, RED]


def main():
    models = saved()
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "axes.labelcolor": INK,
                         "xtick.color": SLATE, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.1), layout="constrained")
    for ax, title, col in zip(axes, ["Correct risk flags", "False alarms"], [1, 0]):
        counts = [np.array(m["metrics"]["all"]["risk"]["matrix"]).sum(0)[col, 1]
                  for m in models.values()]
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.barh(list(models), counts, color=COLORS, height=.48)
        for i, n in enumerate(counts):
            ax.text(n+1.5, i, str(n), va="center", weight="bold")
        ax.set(xlim=(0, 81), xticks=[0, 20, 40, 60, 80])
        ax.tick_params(length=0)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e4e8")
    fig.savefig(OUT/"workload.png", dpi=240)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.4, 2.3), layout="constrained")
    for key, color in zip(["BiLSTM", "FinBERT"], [SLATE, RED]):
        rows = models[key]["history"]
        ax.plot([v["epoch"] for v in rows], [v["objective"] for v in rows],
                color=color, marker="o", ms=4, label=key)
    frozen_path = OUT / "FrozenFinBERT.json"
    if frozen_path.exists():
        rows = json.loads(frozen_path.read_text())["history"]
        ax.plot([v["epoch"] for v in rows], [v["objective"] for v in rows],
                color="#84442d", marker="s", ms=3, ls="--", label="Frozen FinBERT")
    ax.axhline(models["TF-IDF"]["best"]["objective"], color=INK, ls=":", label="TF-IDF")
    ax.set(xlim=(.7, 16.4), ylim=(0, .82), yticks=[0, .2, .4, .6, .8],
           xticks=range(1,17), xlabel="Training epoch", ylabel="Validation score")
    ax.grid(axis="y", color="#e1e4e8")
    ax.legend(loc="lower right", ncol=4, frameon=False, fontsize=8, columnspacing=1.1)
    fig.savefig(OUT/"selection.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
