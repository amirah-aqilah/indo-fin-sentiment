import numpy as np
import pandas as pd

from indofin.sentiment_index import assign_session, build_daily, granger_table


def test_assign_session_rolls_after_close_and_weekends():
    trading = pd.DatetimeIndex(["2026-12-04", "2026-12-07", "2026-12-08"])  # Fri, Mon, Tue
    pub = pd.Series(pd.to_datetime([
        "2026-12-04 09:00",  # Fri morning -> Fri
        "2026-12-04 17:30",  # Fri after close -> Mon
        "2026-12-06 10:00",  # Sunday -> Mon
        "2026-12-08 15:59",  # Tue before close -> Tue
        "2026-12-08 16:30",  # Tue after close -> beyond data -> NaT
    ]))
    got = assign_session(pub, trading)
    assert list(got.iloc[:4].dt.strftime("%m-%d")) == ["12-04", "12-07", "12-07", "12-08"]
    assert pd.isna(got.iloc[4])


def test_build_daily_and_granger_detect_planted_lead():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2026-01-01", periods=250)
    sent = rng.normal(0, 0.3, len(days))
    ret = np.r_[0, 0.8 * sent[:-1]] + rng.normal(0, 0.2, len(days))  # sentiment leads returns by 1 day
    close = pd.Series(1000 * np.exp(np.cumsum(ret) / 100), index=days)
    rows = []
    for d, s in zip(days, sent):
        for k in range(4):
            sc = float(np.clip(s + rng.normal(0, 0.05), -1, 1))
            rows.append({"published": d + pd.Timedelta(hours=9 + k), "score": sc,
                         "p_negative": max(-sc, 0)})
    scored = pd.DataFrame(rows)
    df = build_daily(scored, close)
    assert len(df) > 200 and (df.n_headlines == 4).all()
    gt = granger_table(df, maxlag=2)
    p_lead = gt[(gt.direction == "sentiment -> ret") & (gt.lag == 1)].p_value.iloc[0]
    assert p_lead < 0.01
