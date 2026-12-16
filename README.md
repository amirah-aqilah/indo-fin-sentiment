# indo-fin-sentiment

A sentiment classifier for **Indonesian financial news headlines** from CNBC Indonesia's Market section. It labels each headline **positive, neutral or negative** from an investor's perspective. IndoBERT is fine-tuned in PyTorch and compared against a TF-IDF + logistic regression baseline.

APAN 5910 Deep Learning final project, Fall 2026 · Amirah (aa5816)

## Explore the dashboard

Run `uv run python -m indofin.app` and open http://127.0.0.1:7860. The page uses saved test predictions even when the model files are missing.

- **Overview** compares F1, precision and recall by sentiment. Select a headline below the chart to see where the models disagree.
- **Headlines** filters the 100 test cases by keyword, human label or model error. Export the filtered rows as CSV.
- **Analyze** scores new Indonesian headlines with locally trained models. On a fresh checkout, **Examples** shows saved predictions until you run `bash run.sh` and restart the app. Model weights stay out of Git.
- **Method** shows labeling, training and validation results. Select a cell in either confusion matrix to inspect its headlines.

### Findings

IndoBERT got 64 of 100 headlines right, compared with 63 for TF-IDF and logistic regression. The 95% paired bootstrap interval for the macro F1 difference spans zero (−0.084 to 0.104). This sample does not establish a clear winner.

The two models disagree on 25 headlines. Try searching for “Meski IHSG Turun” to see how a falling index and foreign buying occur in the same headline. Then search for “boncos”, an informal term for a loss. IndoBERT predicted positive while the baseline and human label were negative. This is an error example, not proof of why it happened.

### Offline presentation

Run `uv run python -m indofin.app --export IndoFin.html` to create a self-contained report. Choose an unused filename. The report includes probabilities for the test headlines when local models reproduce the saved predictions. It does not include model weights or require a server. Use the local app to classify new text.

## Why

Most financial sentiment models (FinBERT, Financial PhraseBank) only work in English. A model for Indonesian market news would help an investor-relations team, like the one at OJK, track how the market is being talked about.

## Data

| Split | Headlines | Labels |
|---|---|---|
| Train | 350 | AI-assisted (Claude, following [`docs/labeling_guidelines.md`](docs/labeling_guidelines.md)) |
| Validation | 50 | AI-assisted |
| Test | 100 | **Hand-labeled by me**, roughly equal across the 3 classes |

All headlines come from CNBC Indonesia's Market news index (3,198 scraped, Sep–Dec 2026). The test headlines are never used for training, and I labeled them without seeing the AI labels.

## Models and metrics

- **Baseline:** TF-IDF (word + character n-grams) + logistic regression
- **Deep learning:** `indobenchmark/indobert-base-p1` fine-tuned with a PyTorch training loop
- **Metrics on the test set:** macro-F1, accuracy, confusion matrix

## Run it

```bash
bash run.sh                       # set up, train IndoBERT, evaluate (needs internet for the model download)
uv run python -m indofin.app      # demo at http://127.0.0.1:7860
```

Step by step:

```bash
uv sync
uv run python -m indofin.scrape              # scrape headlines
uv run python -m indofin.labeling prepare    # sample headlines into AI-labeling batches
uv run python -m indofin.labeling split      # 350 train / 50 val + 100 test headlines to hand-label
uv run python -m indofin.labeling finalize   # after hand-labeling: build test set
uv run python -m indofin.train               # fine-tune IndoBERT
uv run python -m indofin.evaluate            # metrics + figures in results/
uv run python -m indofin.app                 # demo
```

Python tests use `uv run pytest`. Run the filter tests with `node --test tests/dashboard.test.js` (Node 18 or later).

## Files

```
src/indofin/
  scrape.py      scraper
  labeling.py    labeling batches + train/val/test splits
  baselines.py   TF-IDF + logistic regression
  train.py       IndoBERT fine-tuning (PyTorch)
  predict.py     run a trained model on new text
  evaluate.py    macro-F1, accuracy, confusion matrices, figures
  app.py         dashboard server, local predictions and HTML export
  web/           dashboard layout, charts and filters
docs/            labeling guidelines, coding-agent log
results/         metrics and figures
```

## References

- CNBC Indonesia Market news index: https://www.cnbcindonesia.com/market/indeks/5
- Wilie et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL. (IndoBERT)
- Koto et al. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP.* COLING.
- Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo et al. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.* JASIST.
