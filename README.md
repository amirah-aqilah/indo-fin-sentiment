# indo-fin-sentiment

A sentiment classifier for **Indonesian financial news headlines** from CNBC Indonesia's Market section. It labels each headline **positive, neutral or negative** from an investor's perspective. IndoBERT is fine-tuned in PyTorch and compared against a TF-IDF + logistic regression baseline.

APAN 5910 Deep Learning final project, Fall 2026 · Amirah (aa5816)

## Explore the dashboard

Run `uv run python -m indofin.app` and open http://127.0.0.1:7860. A fresh checkout opens the saved test results without downloading model weights.

- **Test results** compares accuracy, macro F1 and F1 by sentiment. Expand the charts for class scores, confusion matrices and training history.
- **Explore predictions** filters all 100 headlines by keyword, human label, model error or disagreement. Try “Models disagree” to inspect the 25 cases where the predictions differ.
- **Analyze a headline** shows class probabilities for each available model after training with `bash run.sh`. Restart the dashboard after training.

IndoBERT classified 64 of 100 headlines correctly and TF-IDF classified 63. The bootstrap interval for the macro F1 difference includes zero, so this sample does not establish a clear winner.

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

Tests (offline): `uv run pytest`

## Files

```
src/indofin/
  scrape.py      scraper
  labeling.py    labeling batches + train/val/test splits
  baselines.py   TF-IDF + logistic regression
  train.py       IndoBERT fine-tuning (PyTorch)
  predict.py     run a trained model on new text
  evaluate.py    macro-F1, accuracy, confusion matrices, figures
  app.py         Gradio demo
docs/            labeling guidelines, coding-agent log
results/         metrics and figures
```

## References

- CNBC Indonesia Market news index: https://www.cnbcindonesia.com/market/indeks/5
- Wilie et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL. (IndoBERT)
- Koto et al. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP.* COLING.
- Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo et al. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.* JASIST.
