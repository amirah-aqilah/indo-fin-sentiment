"""Daily news sentiment index vs IHSG (Jakarta Composite, ^JKSE).

    uv run python -m indofin.sentiment_index
    uv run python -m indofin.sentiment_index --model models/indobert_ft --jci-csv my_jci.csv

Steps
1. Score every scraped headline with the fine-tuned model
   (score = P(positive) - P(negative), in [-1, 1]).
2. Assign each headline to the trading session it can affect: news after
   the 16:00 WIB close, or on a non-trading day, counts toward the next
   trading day.
3. Daily index = mean score across that session's headlines.
4. Compare with IHSG log returns: correlation, ADF stationarity tests and
   Granger causality in both directions (lags 1-5).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

from indofin.config import DATA, FIGURES, HEADLINES_CSV, MODELS, RESULTS, ensure_dirs

PRED_ALL = DATA / "predictions_all.csv"
CLOSE_HOUR = 16  # IDX closes 16:00 WIB


def score_headlines(model_dir: Path, force: bool = False) -> pd.DataFrame:
    if PRED_ALL.exists() and not force:
        print(f"using cached {PRED_ALL} (pass --rescore to redo)")
        return pd.read_csv(PRED_ALL, parse_dates=["published"])
    from indofin.labeling import load_headlines
    from indofin.predict import HFClassifier

    df = load_headlines(HEADLINES_CSV)
    probs = HFClassifier(str(model_dir)).predict_proba(df.headline, batch_size=128)
    df["p_negative"], df["p_neutral"], df["p_positive"] = probs.T
    df["score"] = df.p_positive - df.p_negative
    df[["article_id", "published", "headline", "p_negative", "p_neutral", "p_positive", "score"]].to_csv(PRED_ALL, index=False)
    return df


def assign_session(published: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map each timestamp to the first trading day whose close it precedes."""
    days = pd.DatetimeIndex(sorted(trading_days.normalize().unique()))
    day = published.dt.normalize()
    after_close = published.dt.hour >= CLOSE_HOUR
    target = day + pd.to_timedelta(after_close.astype(int), unit="D")
    idx = days.searchsorted(target, side="left")
    out = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = idx < len(days)
    out[ok] = days[idx[ok]]
    return out


def build_daily(scored: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    prices = prices.sort_index()
    scored = scored.copy()
    scored["session"] = assign_session(scored.published, prices.index)
    daily = scored.dropna(subset=["session"]).groupby("session").agg(
        sentiment=("score", "mean"), n_headlines=("score", "size"),
        share_neg=("p_negative", lambda s: (s > 0.5).mean()),
    )
    df = pd.DataFrame({"close": prices})
    df["ret"] = np.log(df.close).diff() * 100  # % log return
    df = df.join(daily, how="inner").dropna()
    return df[df.n_headlines >= 3]


def granger_table(df: pd.DataFrame, maxlag: int = 5) -> pd.DataFrame:
    rows = []
    for cause, effect in (("sentiment", "ret"), ("ret", "sentiment")):
        try:
            res = grangercausalitytests(df[[effect, cause]], maxlag=maxlag, verbose=False)
        except TypeError:  # statsmodels >= 0.15 removed `verbose`
            res = grangercausalitytests(df[[effect, cause]], maxlag=maxlag)
        for lag, r in res.items():
            f, p, _, _ = r[0]["ssr_ftest"]
            rows.append({"direction": f"{cause} -> {effect}", "lag": lag, "F": round(f, 3), "p_value": round(p, 4)})
    return pd.DataFrame(rows)


def load_jci(start, end, csv: Path | None) -> pd.Series:
    if csv:
        j = pd.read_csv(csv, parse_dates=[0], index_col=0)
        return j.iloc[:, 0].rename("close")
    import yfinance as yf
    j = yf.download("^JKSE", start=start, end=end + pd.Timedelta(days=7), progress=False, auto_adjust=False)
    close = j["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.rename("close").dropna()


def plot_index(df: pd.DataFrame, path: Path) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(df.index, df.close, color="#333", lw=1.2, label="IHSG close")
    a1.set_ylabel("IHSG")
    b = a1.twinx()
    b.plot(df.index, df.sentiment.rolling(5, min_periods=1).mean(), color="#2b6cb0", lw=1.4, label="sentiment (5-day MA)")
    b.axhline(0, color="#2b6cb0", lw=0.5, ls=":")
    b.set_ylabel("news sentiment", color="#2b6cb0")
    a1.set_title("CNBC Indonesia market-news sentiment vs IHSG")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    a2.bar(df.index, df.n_headlines, color="#9aa5b1", width=1.0)
    a2.set_ylabel("headlines/day")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    pairs = [("same day", df.sentiment, df.ret), ("next day", df.sentiment.iloc[:-1], df.ret.shift(-1).iloc[:-1])]
    for ax, (title, x, y) in zip(axes, pairs):
        ax.scatter(x, y, s=12, alpha=0.6, color="#2b6cb0")
        r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"{title}: r = {r:.2f}")
        ax.set_xlabel("daily sentiment index")
        ax.axhline(0, color="grey", lw=0.5)
    axes[0].set_ylabel("IHSG log return (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=MODELS / "indobert_ft")
    p.add_argument("--jci-csv", type=Path, default=None, help="optional CSV (date, close) instead of yfinance")
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--maxlag", type=int, default=5)
    args = p.parse_args()
    ensure_dirs()

    scored = score_headlines(args.model, args.rescore)
    jci = load_jci(scored.published.min(), scored.published.max(), args.jci_csv)
    df = build_daily(scored, jci)
    df.to_csv(RESULTS / "sentiment_index_daily.csv")
    print(f"{len(df)} trading days, {df.index.min().date()} to {df.index.max().date()}, "
          f"median {df.n_headlines.median():.0f} headlines/day")

    print(f"\ncorr(sentiment_t, ret_t)   = {df.sentiment.corr(df.ret):.3f}")
    print(f"corr(sentiment_t, ret_t+1) = {df.sentiment.corr(df.ret.shift(-1)):.3f}")
    print(f"corr(ret_t, sentiment_t+1) = {df.ret.corr(df.sentiment.shift(-1)):.3f}")
    for col in ("sentiment", "ret"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            stat, pval = adfuller(df[col])[:2]
        print(f"ADF {col}: stat {stat:.2f}, p {pval:.4f}")

    gt = granger_table(df, args.maxlag)
    gt.to_csv(RESULTS / "granger.csv", index=False)
    print("\nGranger causality (ssr F-test):\n" + gt.to_string(index=False))

    plot_index(df, FIGURES / "sentiment_vs_ihsg.png")
    plot_scatter(df, FIGURES / "sentiment_return_scatter.png")
    print(f"\nfigures -> {FIGURES}")


if __name__ == "__main__":
    main()
