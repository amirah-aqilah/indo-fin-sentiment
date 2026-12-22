"""Read English originals and translations linked to the original article IDs."""
import pandas as pd

from indofin.config import DATA


def datasets():
    train = pd.read_csv(DATA / "english/antara.csv")
    translations = pd.read_csv(DATA / "english/translations.csv")
    gold = pd.read_csv(DATA / "splits/test.csv").rename(columns={"headline": "original"})
    raw = pd.read_csv(DATA / "raw/cnbc_market_headlines.csv", usecols=["article_id", "url"])
    test = translations.merge(gold, on="article_id", validate="one_to_one").merge(
        raw, on="article_id", validate="one_to_one")
    if len(test) != len(gold) or len(test) != len(translations):
        raise ValueError("Each test ID needs one original, translation and URL")
    test["date"] = test.published.str[:10]
    train["original"] = ""
    train["source"], test["source"] = "ANTARA", "CNBC Indonesia"
    combined = pd.concat([train, test])
    if combined.url.duplicated().any() or combined.headline.str.lower().duplicated().any():
        raise ValueError("Repeated URL or English headline across the two samples")
    return train, test
