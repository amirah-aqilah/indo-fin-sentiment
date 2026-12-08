# indo-fin-sentiment

A model that reads **Indonesian financial news headlines** and labels them **positive, neutral or negative**. IndoBERT is fine-tuned in PyTorch on ~2,500 CNBC Indonesia headlines and compared against two baselines. A Gradio app lets you try it on any headline.

APAN 5910 Deep Learning final project, Fall 2026 · Amirah (aa5816)

## Why

Most financial sentiment models (FinBERT, Financial PhraseBank) only work in English. Existing Indonesian sentiment models are trained on product and app reviews, not market news, so they don't know that *asing keluar* (foreign outflow) or *terkoreksi* is bad news for investors.

## Run it

```bash
uv sync
uv run python -m indofin.app          # demo at http://127.0.0.1:7860 (needs a trained model, see below)
```

## Full pipeline

```bash
uv run python -m indofin.scrape              # 1. scrape ~3,000 headlines (~5 min)
uv run python -m indofin.labeling prepare    # 2. sample headlines into labeling batches
#    labels go in data/labels/llm/ (LLM, Claude) and data/labels/gold_labeled.csv (human check)
uv run python -m indofin.labeling merge      # 3. build train / val / test splits
uv run python -m indofin.train               # 4. fine-tune IndoBERT
uv run python -m indofin.evaluate            # 5. compare models, make figures
uv run python -m indofin.app                 # 6. demo
```

Tests (offline): `uv run pytest`

## How it works

1. **Data:** headlines from CNBC Indonesia's Market section.
2. **Labels:** Claude labels every headline using [`docs/labeling_guidelines.md`](docs/labeling_guidelines.md). A held-out set of 200 is used only for testing.
3. **Models:**
   - **TF-IDF + logistic regression:** classic ML baseline
   - **Off-the-shelf** `w11wo/indonesian-roberta-base-sentiment-classifier`: an existing Indonesian sentiment model trained on reviews, used without finance training
   - **IndoBERT** (`indobenchmark/indobert-base-p1`) fine-tuned on our headlines
4. **Metric:** macro-F1, which treats the three classes equally, so a model can't score well by always predicting `neutral`.

## Files

```
src/indofin/
  scrape.py      scraper
  labeling.py    labeling batches + train/val/test split
  baselines.py   TF-IDF + logistic regression
  train.py       IndoBERT fine-tuning (PyTorch)
  predict.py     run a trained model on new text
  evaluate.py    metrics + figures
  app.py         Gradio demo
docs/            labeling guidelines, coding-agent log
results/         metrics and figures
```

## Data and references

- CNBC Indonesia Market news index: https://www.cnbcindonesia.com/market/indeks/5 (robots.txt allows crawling; headlines only, non-commercial coursework)
- Wilie et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL.
- Koto et al. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP.* COLING.
- Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo et al. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.* JASIST.
