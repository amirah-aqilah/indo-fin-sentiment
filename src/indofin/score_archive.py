"""Save sentiment for the news monitor without changing the held-out evaluation."""

from hashlib import sha256

import pandas as pd

from indofin.config import FINETUNED, HEADLINES_CSV, RESULTS
from indofin.labeling import headline_text


def text_key(text):
    return sha256(text.encode("utf-8")).hexdigest()


def main():
    import joblib
    import torch
    from indofin.baselines import TFIDF_PATH
    from indofin.predict import HFClassifier

    torch.set_num_threads(min(4, torch.get_num_threads()))
    articles = pd.read_csv(HEADLINES_CSV)
    texts = headline_text(articles.headline).drop_duplicates().tolist()
    scores = pd.DataFrame({
        "text_key": [text_key(t) for t in texts],
        "bert": HFClassifier(str(FINETUNED)).predict(texts, batch_size=32),
        "baseline": joblib.load(TFIDF_PATH).predict(texts),
    })
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "archive_scores.csv", index=False)
    print(f"Scored {len(scores):,} unique headlines.")


if __name__ == "__main__":
    main()
