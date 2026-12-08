# indo-fin-sentiment

Sentiment classification (negative / neutral / positive) of **Indonesian-language financial news headlines**. IndoBERT is fine-tuned in PyTorch on LLM-labeled headlines, evaluated on a human-labeled gold set, and compared against lexicon, TF-IDF and off-the-shelf baselines. The predictions are then aggregated into a **daily market sentiment index** and tested against IHSG (Jakarta Composite Index) returns with Granger causality.

APAN 5910 Deep Learning final project, Fall 2026 · Amirah (aa5816)

## Why

Most financial sentiment work (FinBERT, Financial PhraseBank) is English-only. The available Indonesian sentiment models (e.g. trained on IndoNLU's SmSA) learn from product and app reviews, not market news, where words like *koreksi*, *asing keluar* or *net sell* carry the signal. A regulator's investor-relations team monitoring market mood needs a model that reads Indonesian financial headlines correctly.

## Quick start (demo only)

```bash
git clone <repo-url> && cd indo-fin-sentiment
uv sync
uv run python -m indofin.app      # http://127.0.0.1:7860
```

The demo needs a trained model in `models/indobert_ft/`. Models aren't committed (~500 MB), so run the pipeline below first.

## Full pipeline

| Step | Command | Output |
|---|---|---|
| 1. Scrape headlines | `uv run python -m indofin.scrape --pages 1000` | `data/raw/cnbc_market_headlines.csv` |
| 2. Sample for labeling | `uv run python -m indofin.labeling prepare` | `data/labels/batches/`, `data/labels/gold_to_label.csv` |
| 3a. LLM labels | Claude labels each batch → `data/labels/llm/batch_XX.csv` | |
| 3b. Human gold labels | fill `gold_to_label.csv` using `docs/labeling_guidelines.md`, save as `data/labels/gold_labeled.csv` | |
| 4. Build splits | `uv run python -m indofin.labeling merge` | `data/splits/{train,val,test}.csv` + LLM-vs-human agreement |
| 5. Train + evaluate | `uv run python -m indofin.experiments` | `models/*`, `results/metrics.csv`, `results/figures/` |
| 6. Sentiment index | `uv run python -m indofin.sentiment_index` | `results/sentiment_index_daily.csv`, `results/granger.csv` |
| 7. Demo | `uv run python -m indofin.app` | |

Steps 1, 5 and 6 need internet access (CNBC Indonesia, Hugging Face, Yahoo Finance). Training runs on an Apple Silicon GPU (MPS), CUDA or CPU automatically.

Tests (offline, using a tiny random BERT): `uv run pytest`

## Design

- **Labels:** an LLM labels ~3,000 headlines (cheap and scalable). I hand-label 300 of them blind as the **test set**, so every model, and the LLM itself, is scored against human judgement. Guidelines: [`docs/labeling_guidelines.md`](docs/labeling_guidelines.md).
- **Models compared:**
  - Lexicon of Indonesian finance words (no training)
  - TF-IDF (word + char n-grams) + logistic regression
  - Off-the-shelf `w11wo/indonesian-roberta-base-sentiment-classifier` (SmSA reviews, no finance fine-tuning)
  - `indobenchmark/indobert-base-p1` fully fine-tuned
  - Same model with a frozen encoder (linear probe)
  - Fine-tuned on 10 / 25 / 50% of the training data (learning curve)
  - The LLM labels themselves (teacher reference)
- **Metric:** macro-F1 (the classes are imbalanced, so accuracy alone would flatter models that over-predict `neutral`), plus per-class F1 and Cohen's kappa.
- **Index:** score = P(pos) − P(neg) per headline. Headlines published after the 16:00 WIB close, or on non-trading days, count toward the next session. The daily mean is compared with IHSG log returns.

## Repo layout

```
src/indofin/
  scrape.py           CNBC Indonesia market index scraper
  labeling.py         labeling batches, gold set, train/val/test splits
  baselines.py        lexicon + TF-IDF/LR
  train.py            PyTorch fine-tuning loop
  predict.py          inference wrapper (label-order safe)
  experiments.py      runs all training configs, then evaluate
  evaluate.py         metrics + figures on the gold test set
  sentiment_index.py  daily index, ADF, Granger vs IHSG
  app.py              Gradio demo
docs/                 labeling guidelines, coding-agent log
tests/                offline tests
```

## Data and references

- Headlines: CNBC Indonesia, Market channel index, https://www.cnbcindonesia.com/market/indeks/5 (robots.txt permits crawling; headlines only, used for non-commercial coursework)
- IHSG prices: Yahoo Finance `^JKSE` via `yfinance`
- Wilie et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL. (IndoBERT, SmSA)
- Koto et al. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP.* COLING.
- Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo et al. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.* JASIST. (Financial PhraseBank)
- Tetlock (2007). *Giving Content to Investor Sentiment: The Role of Media in the Stock Market.* Journal of Finance.
