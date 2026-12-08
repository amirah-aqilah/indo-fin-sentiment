"""Prepare labeling batches and merge labels into train / val / test splits.

Workflow
--------
1. ``uv run python -m indofin.labeling prepare``
     Samples headlines for labeling and writes
       data/labels/batches/batch_XX.csv   -> labeled by the LLM (Claude)
       data/labels/gold_to_label.csv      -> hand-labeled by me (a subset of the batches,
                                             so the LLM labels it blind too)
2. LLM labels go in data/labels/llm/batch_XX.csv  (columns: article_id,label)
   Hand labels: fill the `label` column of gold_to_label.csv and save it as
   data/labels/gold_labeled.csv
3. ``uv run python -m indofin.labeling merge``
     Writes data/splits/{train,val,test}.csv and prints LLM-vs-human agreement.

The gold set is held out completely: it's the test set for every model,
labeled by a human, so model scores aren't measured against LLM labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score
from sklearn.model_selection import train_test_split

from indofin.config import DATA, HEADLINES_CSV, LABELS, LABELS_DIR, SEED

BATCH_DIR = LABELS_DIR / "batches"
LLM_DIR = LABELS_DIR / "llm"
GOLD_TODO = LABELS_DIR / "gold_to_label.csv"
GOLD_DONE = LABELS_DIR / "gold_labeled.csv"
SAMPLE = LABELS_DIR / "sample.csv"
SPLITS = DATA / "splits"


def load_headlines(path: Path = HEADLINES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"article_id": str})
    # drop media prefixes like "Video: " / "Foto: " so they don't become a shortcut feature
    df["headline"] = (df["headline"].astype(str).str.replace(r"^(Video|Foto|Infografis)\s*:\s*", "", regex=True)
                      .str.strip())
    df = df.drop_duplicates("article_id").drop_duplicates("headline")
    df["published"] = pd.to_datetime(df["published"])
    return df.sort_values("published").reset_index(drop=True)


def prepare(n_label: int, n_gold: int, batch_size: int) -> None:
    df = load_headlines()
    if len(df) < n_label:
        print(f"only {len(df)} unique headlines; labeling all of them")
        n_label = len(df)
    sample = df.sample(n=n_label, random_state=SEED).reset_index(drop=True)
    sample["is_gold"] = False
    sample.loc[sample.sample(n=n_gold, random_state=SEED + 1).index, "is_gold"] = True
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE, index=False)

    gold = sample[sample.is_gold][["article_id", "headline"]].copy()
    gold["label"] = ""
    gold.to_csv(GOLD_TODO, index=False)

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(sample), batch_size):
        part = sample.iloc[i : i + batch_size][["article_id", "headline"]]
        part.to_csv(BATCH_DIR / f"batch_{i // batch_size + 1:02d}.csv", index=False)
    n_batches = (len(sample) + batch_size - 1) // batch_size
    print(f"{len(df)} unique headlines; sampled {len(sample)} into {n_batches} batches")
    print(f"gold set to hand-label: {GOLD_TODO} ({n_gold} rows)")


def _read_labels(path_or_dir: Path) -> pd.DataFrame:
    files = sorted(path_or_dir.glob("*.csv")) if path_or_dir.is_dir() else [path_or_dir]
    df = pd.concat([pd.read_csv(f, dtype={"article_id": str}) for f in files], ignore_index=True)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    bad = df[~df["label"].isin(LABELS)]
    if len(bad):
        raise ValueError(f"{len(bad)} rows with invalid labels, e.g.\n{bad.head()}")
    if df["article_id"].duplicated().any():
        raise ValueError("duplicate article_id in labels")
    return df[["article_id", "label"]]


def merge(val_frac: float) -> None:
    sample = pd.read_csv(SAMPLE, dtype={"article_id": str})
    llm = _read_labels(LLM_DIR).rename(columns={"label": "llm_label"})
    df = sample.merge(llm, on="article_id", how="left")
    missing = df["llm_label"].isna().sum()
    if missing:
        print(f"warning: {missing} sampled headlines have no LLM label yet; dropping them")
        df = df.dropna(subset=["llm_label"])

    SPLITS.mkdir(parents=True, exist_ok=True)
    pool = df[~df.is_gold]
    train, val = train_test_split(
        pool, test_size=val_frac, random_state=SEED, stratify=pool["llm_label"]
    )
    cols = ["article_id", "published", "headline"]
    train[cols + ["llm_label"]].rename(columns={"llm_label": "label"}).to_csv(SPLITS / "train.csv", index=False)
    val[cols + ["llm_label"]].rename(columns={"llm_label": "label"}).to_csv(SPLITS / "val.csv", index=False)
    print(f"train {len(train)}  val {len(val)}  (LLM labels)")
    print("train label dist:\n" + train["llm_label"].value_counts(normalize=True).round(3).to_string())

    if not GOLD_DONE.exists():
        # fallback: test on held-out LLM labels (weaker -- note it in the report)
        test = df[df.is_gold][cols + ["llm_label"]].rename(columns={"llm_label": "label"})
        test.to_csv(SPLITS / "test.csv", index=False)
        print(f"\nno {GOLD_DONE.name}: test set ({len(test)}) uses held-out LLM labels. "
              f"Hand-label {GOLD_TODO.name} and rerun for a human-checked test set.")
        return
    gold = _read_labels(GOLD_DONE)
    test = df[df.is_gold][cols + ["llm_label"]].merge(gold, on="article_id")
    test.to_csv(SPLITS / "test.csv", index=False)
    print(f"\ntest (human gold) {len(test)}")
    print("human label dist:\n" + test["label"].value_counts(normalize=True).round(3).to_string())
    print(f"\nLLM vs human: accuracy {(test.label == test.llm_label).mean():.3f}, "
          f"Cohen's kappa {cohen_kappa_score(test.label, test.llm_label):.3f}")
    print(classification_report(test.label, test.llm_label, labels=LABELS, digits=3))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--n-label", type=int, default=2500)
    pp.add_argument("--n-gold", type=int, default=200)
    pp.add_argument("--batch-size", type=int, default=250)
    pm = sub.add_parser("merge")
    pm.add_argument("--val-frac", type=float, default=0.15)
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.n_label, args.n_gold, args.batch_size)
    else:
        merge(args.val_frac)


if __name__ == "__main__":
    main()
