"""Fit two independent outputs on English headlines and export a portable model."""
from __future__ import annotations
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold
from torch import nn

from indofin.config import DATA, RESULTS, SEED
from indofin.english import datasets

WEB = Path(__file__).parent / "web"
TASKS = ("sector", "risk")


# Prespecified word families supplement the sparse vocabulary. Both models see
# the same features. They learn the association with each class from data.
FAMILIES = {
    "borrow": r"loans?|credit|borrow[a-z]*|lend[a-z]*|mortgages?|arrears|defaults?|delinqu[a-z]*|npl|overdue|unpaid|collateral|debtors?|nonperforming|repayments?",
    "cash": r"liquidity|deposits?|depositors?|withdraw[a-z]*|outflows?|inflows?|reserves?|cash|refinanc[a-z]*|funding|redemptions?|auction|issuance|oversubscribed",
    "quotes": r"rupiah|currency|exchange rate|dollar|forex|yields?|interest rates?|benchmark|rate hike|inflation|prices?|stock index|jci|ihsg",
    "incident": r"hack[a-z]*|cyber[a-z]*|outages?|fraud|scams?|security|breach|embezzlement|disruption|theft",
    "rules": r"regulat[a-z]*|reforms?|rules?|penalt[a-z]*|illegal|complian[a-z]*|fines?|sanctions?|oversight|investigation|manipulat[a-z]*",
    "business": r"merg[a-z]*|acqui[a-z]*|buyout|divest[a-z]*|takeover|restructur[a-z]*|expansion|subsidiar[a-z]*",
    "lenders": r"banks?|banking|lenders?|bri|bca|bni|btn|bsi|mandiri|bbri|depositors?",
    "trading": r"stock[a-z]*|shares?|bourse|exchange|idx|ihsg|jci|msci|ftse|ipo[a-z]*|equity|capital market[a-z]*",
    "fiscal": r"budget|tax[a-z]*|fiscal|state revenue|finance minist[a-z]*|sovereign|danantara|subsid[a-z]*",
    "monetary": r"bi|bank indonesia|central bank|rupiah|monetary|forex|fx|dollar",
    "cover": r"insurance|insurers?|pensions?|policyholder[a-z]*|premiums?",
    "digital": r"fintech|qris|crypto[a-z]*|payments?|blockchain|wallet[a-z]*",
}


def tokens(text):
    text = re.sub(r"\b(?:bank indonesia|central bank)\b", "bi", text.lower())
    for key, pattern in FAMILIES.items():
        if re.search(r"\b(?:"+pattern+r")\b",text.lower()):
            yield from ["@"+key]*10
    words = re.findall("[a-z]+", text.lower())
    for word in words:
        yield word
        padded = "^"+word+"$"
        for i in range(len(padded)-3):
            yield "#"+padded[i:i+4]


def samples():
    native, translated = datasets()
    review = pd.read_csv(DATA / "english/review.csv")
    frame = pd.concat([native, translated], ignore_index=True)
    frame["id"] = frame.article_id.astype(str)
    order = {str(key): i for i, key in enumerate(review.article_id)}
    frame["position"] = frame.id.map(order).fillna(-1).astype(int)
    assert len(order) == (frame.position >= 0).sum() == 100
    assert frame.id.is_unique
    return frame


class Router(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 80), nn.ReLU(), nn.Dropout(.3),
                                    nn.Linear(80, 40), nn.ReLU())
        self.heads = nn.ModuleList(nn.Linear(40, len(classes[k])) for k in TASKS)

    def forward(self, x):
        features = self.layers(x)
        return [head(features) for head in self.heads]


def fit(train, test, classes, seed):
    torch.manual_seed(seed)
    vector = TfidfVectorizer(analyzer=tokens, min_df=2, sublinear_tf=True, dtype=np.float32)
    x = torch.from_numpy(vector.fit_transform(train.headline).toarray())
    z = torch.from_numpy(vector.transform(test.headline).toarray())
    net = Router(x.shape[1], classes)
    targets = [torch.tensor([classes[k].index(v) for v in train[k]]) for k in TASKS]
    losses = [nn.CrossEntropyLoss(weight=y.bincount(minlength=len(classes[k])).clamp(min=1).float().rsqrt())
              for k, y in zip(TASKS, targets)]
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004)
    for _ in range(24):
        for idx in torch.randperm(len(x)).split(48):
            optimizer.zero_grad()
            out = net(x[idx])
            loss = sum(f(o, y[idx]) for f, o, y in zip(losses, out, targets))
            loss.backward()
            optimizer.step()
    net.eval()
    preds = {}
    linear = {}
    with torch.no_grad():
        for k, logits in zip(TASKS, net(z)):
            preds[k] = np.array(classes[k])[logits.argmax(1).numpy()]
            lr = LogisticRegression(C=5, class_weight="balanced", max_iter=500)
            lr.fit(x.numpy(), train[k])
            preds[k+"Base"] = lr.predict(z.numpy())
            linear[k] = dict(weights=lr.coef_.round(7).tolist(), bias=lr.intercept_.round(7).tolist())
    return preds, net, vector, linear


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    df = samples()
    train = df[df.position < 0].reset_index(drop=True)
    test = df[df.position >= 0].sort_values("position").reset_index(drop=True)
    classes = {k: sorted(train[k].unique()) for k in TASKS}
    for i, (a,b) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(train)):
        preds, _, _, _ = fit(train.iloc[a], train.iloc[b], classes, SEED+i)
        for k,v in preds.items():
            train.loc[b, k+"Pred"] = v
    # Fit without the 100 evaluation headlines. Their AI labels are for comparison only.
    preds, model, vector, linear = fit(train, test, classes, SEED)
    for k, values in preds.items():
        test[k+"Pred"] = values
    metrics = {}
    for task in TASKS:
        for model_key in (task, task+"Base"):
            y, pred = train[task], train[model_key+"Pred"]
            metrics[model_key] = dict(acc=accuracy_score(y,pred), macro=f1_score(y,pred,average="macro"))
    combined = pd.concat([train, test]).sort_values(["date","id"], ascending=False)
    fields = ["id","position","date","source","headline","url","original","topic"]
    for k in TASKS:
        combined["tag"+k] = combined[k]
        fields.extend(["tag"+k, k+"Pred", k+"BasePred"])
    report = dict(linear=linear, families=FAMILIES, rows=combined[fields].to_dict("records"), classes=classes, metrics=metrics,
                  weights={k: v.numpy().astype(float).round(7).tolist() for k,v in model.state_dict().items()},
                  vocab=vector.get_feature_names_out().tolist(), idf=vector.idf_.tolist())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"routing.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",",":")))
    print(metrics)


def render(path=RESULTS/"routing.json"):
    data = path.read_text().replace("<", "\\u003c")
    return ((WEB/"edition.html").read_text()
            .replace("/*CSS*/", (WEB/"edition.css").read_text())
            .replace("/*JS*/", (WEB/"edition.js").read_text())
            .replace("/*DATA*/",data))


def label_form():
    items = pd.read_csv(DATA/"english/review.csv", dtype=str)[["article_id","headline"]]
    return (WEB/"label.html").read_text().replace("/*ITEMS*/",items.to_json(orient="records").replace("<","\\u003c"))


if __name__ == "__main__":
    main()
