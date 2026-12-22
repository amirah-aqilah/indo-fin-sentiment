"""Re-score saved decisions. Optional CSV must be a complete, separate review."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from indofin import study as st
from indofin.demo import saved


def read_review(path, frame, sectors):
    review = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(review) != ["article_id", "sector", "risk"] or not review.article_id.is_unique:
        raise ValueError("Use the review form CSV. Duplicate IDs are invalid.")
    if set(review.article_id) != set(frame.id):
        raise ValueError("A full review requires exactly the 100 test IDs.")
    review = review.set_index("article_id").loc[frame.id]
    risks = [s.split("|") if s != "No clear risk" else [] for s in review.risk]
    if not set(review.sector) <= set(sectors) or any(
        len(r) != len(set(r)) or not set(r) <= set(st.RISKS) for r in risks
    ):
        raise ValueError("Invalid sector or risk selection.")
    return frame.assign(sector=review.sector.tolist(), risks=risks)


def resample(ref, decisions, weights):
    # Each row of weights counts sampled occurrences of the original headlines.
    tp = weights @ (ref * decisions)
    denom = weights @ (ref + decisions)
    return (2 * tp / np.maximum(denom, 1)).mean(axis=1)


def audit(path=None):
    frame, sectors = st.load_frame()
    test = frame.loc[frame.split == "test"].sort_values("position")
    if path:
        test = read_review(path, test, sectors)
    target = st.labels(test, sectors)
    multi = target[1].sum(1) > 1
    output = {"reference": "review CSV" if path else "AI", "multiple": int(multi.sum())}
    rng = np.random.default_rng(st.SEED)
    # Retain the two sampling strata and use identical draws across models.
    weights = np.hstack([rng.multinomial(50, np.full(50, .02), 5000) for _ in range(2)])
    draws = {}
    for name, result in saved().items():
        sec, risks = zip(*(result["predictions"][key] for key in test.id))
        pred = st.labels(test.assign(sector=list(sec), risks=list(risks)), sectors)
        stats = st.report(target, pred, sectors)
        tn, fp, fn, tp = np.sum(stats["risk"]["matrix"], axis=0).ravel().tolist()
        output[name] = dict(scores=stats, tn=tn, fp=fp, fn=fn, tp=tp,
                            multi_exact=int((pred[1][multi] == target[1][multi]).all(1).sum()))
        onehot = np.eye(len(sectors), dtype=int)
        draws[name] = [resample(onehot[target[0]], onehot[pred[0]], weights),
                       resample(target[1], pred[1], weights)]
    output["FinBERT_minus_TF-IDF_95pct"] = {
        key: np.quantile(draws["FinBERT"][i] - draws["TF-IDF"][i], [.025, .975]).tolist()
        for i, key in enumerate(["sector", "risk"])
    }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path)
    print(json.dumps(audit(parser.parse_args().review), indent=2, allow_nan=False))
