"""Labeling workflow and train / val / test splits.

Design (matches the project proposal)
-------------------------------------
- ~500 headlines are used for modeling:
    350 train + 50 val  -> AI-labeled (Claude, following docs/labeling_guidelines.md)
    100 test            -> labeled by hand (me), roughly balanced across the 3 classes
- The test headlines are never used for training, and I label them without
  seeing the AI labels, so the test set measures models against human judgement.

Steps
-----
1. ``uv run python -m indofin.labeling prepare``
     Sample headlines from the scrape into AI-labeling batches
     (data/labels/batches/ -> AI labels in data/labels/llm/).
2. ``uv run python -m indofin.labeling split``
     Build train/val (350/50) from AI-labeled headlines and pick 100 test
     headlines, balanced using the AI labels as a rough guide.
     Writes data/splits/{train,val}.csv and data/labels/test_to_label.csv
     (headlines only, no labels shown).
3. Hand-label the 100 test headlines -> data/labels/test_labeled.csv
   (columns: article_id,label; label = negative/neutral/positive, or n/u/p).
4. ``uv run python -m indofin.labeling finalize``
     Writes data/splits/test.csv and reports how often the AI labels agree
     with mine (results/label_agreement.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

from indofin.config import DATA, HEADLINES_CSV, LABELS, LABELS_DIR, RESULTS, SEED

BATCH_DIR = LABELS_DIR / "batches"
LLM_DIR = LABELS_DIR / "llm"
TEST_TODO = LABELS_DIR / "test_to_label.csv"
TEST_DONE = LABELS_DIR / "test_labeled.csv"
SPLITS = DATA / "splits"
SHORT = {"n": "negative", "u": "neutral", "p": "positive", "neg": "negative", "neu": "neutral", "pos": "positive"}


def headline_text(titles: pd.Series) -> pd.Series:
    """Remove media prefixes before scoring so they cannot become shortcut features."""
    return titles.astype(str).str.replace(r"^(Video|Foto|Infografis)\s*:\s*", "", regex=True).str.strip()


def load_headlines(path: Path = HEADLINES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"article_id": str})
    df["headline"] = headline_text(df.headline)
    df = df.drop_duplicates("article_id").drop_duplicates("headline")
    df["published"] = pd.to_datetime(df["published"])
    return df.sort_values("published").reset_index(drop=True)


def prepare(n_label: int, batch_size: int) -> None:
    df = load_headlines()
    sample = df.sample(n=min(n_label, len(df)), random_state=SEED).reset_index(drop=True)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(sample), batch_size):
        part = sample.iloc[i : i + batch_size][["article_id", "headline"]]
        part.to_csv(BATCH_DIR / f"batch_{i // batch_size + 1:02d}.csv", index=False)
    print(f"{len(df)} unique headlines; {len(sample)} sampled into batches in {BATCH_DIR}")


def _read_labels(path_or_dir: Path) -> pd.DataFrame:
    files = sorted(path_or_dir.glob("*.csv")) if path_or_dir.is_dir() else [path_or_dir]
    df = pd.concat([pd.read_csv(f, dtype={"article_id": str}) for f in files], ignore_index=True)
    df["label"] = df["label"].astype(str).str.strip().str.lower().replace(SHORT)
    bad = df[~df["label"].isin(LABELS)]
    if len(bad):
        raise ValueError(f"{len(bad)} rows with missing/invalid labels, e.g.\n{bad.head()}")
    if df["article_id"].duplicated().any():
        raise ValueError("duplicate article_id in labels")
    return df[["article_id", "label"]]


def ai_labeled() -> pd.DataFrame:
    heads = load_headlines()[["article_id", "published", "headline"]]
    return heads.merge(_read_labels(LLM_DIR), on="article_id")


def split(n_train: int, n_val: int, n_test: int) -> None:
    df = ai_labeled()
    # test: balanced across classes (using AI labels only to pick, not to score)
    per_class = [n_test // 3 + (1 if i < n_test % 3 else 0) for i in range(3)]
    test = pd.concat([df[df.label == lab].sample(k, random_state=SEED)
                      for lab, k in zip(LABELS, per_class)])
    rest = df.drop(test.index)
    pool = rest.sample(n=n_train + n_val, random_state=SEED)
    train, val = train_test_split(pool, test_size=n_val, random_state=SEED, stratify=pool.label)

    SPLITS.mkdir(parents=True, exist_ok=True)
    cols = ["article_id", "published", "headline", "label"]
    train[cols].to_csv(SPLITS / "train.csv", index=False)
    val[cols].to_csv(SPLITS / "val.csv", index=False)
    todo = test.sample(frac=1, random_state=SEED)[["article_id", "headline"]].copy()  # shuffle
    todo["label"] = ""
    todo.to_csv(TEST_TODO, index=False)
    test[["article_id", "label"]].rename(columns={"label": "ai_label"}).to_csv(LABELS_DIR / "test_ai_labels.csv", index=False)
    print(f"train {len(train)}  val {len(val)}  test-to-label {len(todo)}")
    print("train labels:", train.label.value_counts().to_dict())
    print("val labels:  ", val.label.value_counts().to_dict())
    print(f"hand-label {TEST_TODO} -> save as {TEST_DONE.name}")


def finalize() -> None:
    human = _read_labels(TEST_DONE)
    heads = load_headlines()[["article_id", "published", "headline"]]
    test = heads.merge(human, on="article_id")
    ai = pd.read_csv(LABELS_DIR / "test_ai_labels.csv", dtype={"article_id": str})
    test = test.merge(ai, on="article_id", how="left")
    test.to_csv(SPLITS / "test.csv", index=False)
    agree = (test.label == test.ai_label).mean()
    kappa = cohen_kappa_score(test.label, test.ai_label)
    print(f"test {len(test)}: {test.label.value_counts().to_dict()}")
    print(f"AI vs human labels: agreement {agree:.3f}, Cohen's kappa {kappa:.3f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "label_agreement.json").write_text(json.dumps(
        {"n": len(test), "agreement": round(agree, 4), "cohen_kappa": round(kappa, 4),
         "human_label_counts": test.label.value_counts().to_dict()}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--n-label", type=int, default=2000)
    pp.add_argument("--batch-size", type=int, default=250)
    ps = sub.add_parser("split")
    ps.add_argument("--n-train", type=int, default=350)
    ps.add_argument("--n-val", type=int, default=50)
    ps.add_argument("--n-test", type=int, default=100)
    sub.add_parser("finalize")
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.n_label, args.batch_size)
    elif args.cmd == "split":
        split(args.n_train, args.n_val, args.n_test)
    else:
        finalize()


if __name__ == "__main__":
    main()
