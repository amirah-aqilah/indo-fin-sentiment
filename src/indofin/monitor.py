"""Topic and institution mentions in the archived CNBC Indonesia feed."""

import re
from datetime import date, timedelta

import pandas as pd

from indofin.config import LABELS
from indofin.labeling import headline_text
from indofin.score_archive import text_key

# Independent matches allow one story to appear under multiple subjects.
TOPICS = {
    "Insurance": (r"asuransi|reasuransi|polis|jiwasraya|jasindo",
                  "Check which policies qualify for a guarantee. Keep eligibility rules separate from the supervisory status of individual insurers."),
    "IHSG": (r"ihsg|indeks harga saham gabungan",
             "Compare the closing index with the intraday low. Check how many stocks fell before describing a broad sell-off."),
    "Rupiah": (r"rupiah|idr|kurs rupiah",
               "Compare reports from the same trading session with the JISDOR reference rate. Separate price quotes from reports of intervention."),
    "Foreign investors": (r"asing|foreign (?:buy|sell|flow)|capital (?:inflow|outflow)",
                          "Check net purchases separately for equities and bonds. Buying a handful of stocks need not imply a net inflow."),
    "Banking": (r"bank(?! indonesia)|perbankan|perbankan nasional|bankir|bumn perbankan",
                "Check which banks appear repeatedly. Distinguish customer service issues from changes in deposits or funding costs."),
    "Credit": (r"kredit|npl|npf|gagal bayar|kredit macet|pinjol|pinjaman",
               "Separate changes in lending volume from changes in arrears. Look for the reporting period and the loan category."),
    "Liquidity": (r"likuiditas|dana pihak ketiga|dpk|tarik (?:dana|tunai)|simpanan|deposito",
                  "Check whether withdrawal reports describe an operational limit or a change in funding. Compare deposit and loan growth over the same period."),
    "Enforcement": (r"sanksi|denda|didenda|suspensi|disuspensi|cabut izin|dicabut|penindakan",
                    "Identify the authority and the effective date. Separate a proposed penalty from a decision already in force."),
}
BANKS = {
    "BCA": "bca|bbca|bank central asia",
    "BRI": "bri|bbri|bank rakyat indonesia",
    "Bank Mandiri": "bank mandiri|bmri",
    "BNI": "bni|bbni|bank negara indonesia",
    "BTN": "btn|bbtn|bank tabungan negara",
    "BSI": "bsi|bris|bank syariah indonesia",
    "MNC Bank": "mnc bank|bank mnc|babp",
    "CIMB Niaga": "cimb niaga|bnga",
    "Bank Danamon": "danamon|bdmn",
    "Bank Jago": "bank jago|arto",
    "Bank Mega": "bank mega|mega bank",
    "Bank Permata": "bank permata|permatabank|permata bank|bnli",
}
PATTERNS = {name: re.compile(rf"\b(?:{pattern})\b", re.I)
            for name, pattern in {**{k: v[0] for k, v in TOPICS.items()}, **BANKS}.items()}


def mentions(text):
    found = [name for name, pattern in PATTERNS.items() if pattern.search(text)]
    if "Banking" not in found and any(name in BANKS for name in found):
        found.append("Banking")
    return found


def load_archive(raw, scores):
    if not raw.is_file():
        return None
    articles = pd.read_csv(raw).sort_values(["published", "article_id"])
    articles["headline"] = headline_text(articles.headline)
    articles = articles.drop_duplicates("headline")
    if articles.empty:
        return None
    predictions = {}
    if scores.is_file():
        predictions = {r.text_key: (r.bert, r.baseline) for r in pd.read_csv(scores).itertuples()
                       if r.bert in LABELS and r.baseline in LABELS}

    days = {}
    for r in articles.itertuples():
        day, time = r.published.split("T")
        bert, baseline = predictions.get(text_key(r.headline), (None, None))
        url = r.url if str(r.url).startswith("https://www.cnbcindonesia.com/market/") else None
        days.setdefault(day, []).append(dict(id=r.article_id, day=day, time=time[:5], title=r.headline,
                                             url=url, tags=mentions(r.headline), bert=bert, baseline=baseline))
    # Only publish morning editions after the reporting day closes. Require
    # 28 uninterrupted prior days plus the seven-day bank window.
    last = date.fromisoformat(max(days))
    editions = []
    for key in days:
        end = date.fromisoformat(key)
        if end < last and all((end - timedelta(days=i)).isoformat() in days for i in range(35)):
            editions.append((end + timedelta(days=1)).isoformat())
    if not editions:
        return None
    days.pop(last.isoformat())
    return dict(days=days, editions=editions, topics=list(TOPICS), banks=list(BANKS),
                checks={k: v[1] for k, v in TOPICS.items()})
