# Coding agent log

Raw notes on how coding agents were used, for the report's "use of coding agents" section. Add your own impressions as you go: what you had to fix, what surprised you, what you'd do differently.

## Session 1 — Dec 8, Claude (Opus 5.5) in the Claude desktop app, linked to my Mac folder

**Asked for:** topic brainstorm → proposal → full repo scaffold.

**What the agent did**
- Checked the data source before writing code: CNBC Indonesia's robots.txt allows crawling and its market index paginates with `?page=N`; Kontan's robots.txt blocks crawlers, so it was dropped.
- Found that its sandbox couldn't reach CNBC, Hugging Face or Yahoo Finance. It wrote the code there and tested it offline, and I run the network steps on my Mac.
- Wrote the code stage by stage and committed after each stage, with tests:
  - scraper parser tested against an HTML fixture
  - training loop tested with a tiny random BERT built on the fly, so no download was needed
  - Granger test checked on synthetic data with a planted 1-day lead
- Ran the whole pipeline end to end on 5,000 fake headlines before any real data existed.

**What broke / needed fixing**
- Git inside the sandboxed folder failed: the sandbox blocks file deletion and git deletes its own lock files. Fixed by moving the repo to its own folder (`~/Documents/indo-fin-sentiment`) with delete permission scoped to just that folder.
- `statsmodels` removed the `verbose` argument from `grangercausalitytests`, so the first version crashed. Caught by the synthetic test.
- pandas `groupby().apply()` deprecation warning in the data-fraction sampling; replaced with `groupby().sample()`.
- The bar chart title was clipped; caught by actually looking at the PNG.

**Scope change**
- The first version had a sentiment index vs IHSG with Granger tests, a frozen-encoder experiment and a learning curve. I asked the agent to simplify. It cut all of these and kept one fine-tuned model plus two baselines. The earlier version is still in the git history.

**My notes / impressions**
- (fill in)

## Session 2 — Dec 8–9, Claude (Opus 5.5)

- Scraped 3,198 headlines through the desktop app's browser (the sandbox couldn't reach CNBC), after confirming the parser on the live page.
- Labeled 2,000 headlines in 8 batches of 250. Re-scoped to the submitted proposal: 350 train / 50 val (AI labels) + 100 test that I labeled blind in a click-through page the agent built.
- The agent can't type into Terminal, so I ran `bash run.sh` on my Mac (training on MPS: about 40 s).
- Second run failed with "No module named indofin" (likely the macOS hidden flag on the .pth file in an iCloud-synced folder). Fixed by setting PYTHONPATH in run.sh.
- Agent added bootstrap CIs and the AI-label ceiling after seeing the gap between models was small, then checked report claims against the data ("boncos" appears 0 times in train; 21 of 37 IndoBERT errors are on headlines where AI and human labels disagree).

## Session 3, Dec 15 to 16, Codex

- Reviewed the running Gradio interface and redesigned the presentation around the comparison, individual errors and validation results. The original results view hid the charts, changed width between tabs and disabled analysis when weights were absent.
- Verified the original training and validation CSVs matched this checkout, restored the local IndoBERT checkpoint and refit the baseline on the same splits after a scikit-learn version warning. Both models reproduced all 100 saved predictions. No weight files went into Git.
- Added an offline report, filters, error examples and model probability comparisons. The examples illustrate errors without attributing them to proven causes. The updated dashboard uses the saved test predictions rather than the earlier run log, which predates a test-label correction.
- Checked the dashboard with API tests, JavaScript filter tests and a comparison against the saved metrics. The local process still required a restart to view changes.

## Session 4, Dec 16, Codex

- Added a newspaper-style morning brief and bank view using the existing CNBC Indonesia archive. Scored both local models on 3,162 distinct titles. Aligned media-prefix removal with training after a cross-check found mismatches.
- Added keyword and ticker rules, historical shares, exploratory coverage thresholds, editorial summaries keyed to source IDs, and a comparison of alerts under each model. The sentiment test set and trained weights are unchanged.
- Added unit tests for dates, thresholds, score consistency, overlapping subjects, missing data, and source links. The archive includes training examples. No alert performance against financial outcomes was measured.

## Session 5, Dec 17, Codex

- Collected 543 English-language ANTARA titles with URLs. Translated 100 CNBC Indonesia headlines and kept the original text. AI assigned primary sectors, topics and risks, including all 100 English evaluation references. No human labels for the new tasks were claimed.
- Compared a two-head neural classifier against logistic regression, adding financial vocabulary and distinguishing central bank names after checking example errors. Used five-fold development checks and held out 100 ANTARA titles from fitting. Results are provisional agreement with AI annotations.
- Added analyst review, CSV import/export, a separate blind labeling form and four English dashboard sections. The original sentiment project stays separate.

## Session 6, Dec 17, Codex

- The project owner requested distinct sectors and topics, an analyst flag and support for several risk types. The earlier priority score gave no specific reason for review. The study now tests one sector and six binary risks using headline text alone.
- Expanded to 1,000 headlines, preserved the 100 test IDs and created a sector-stratified validation set. AI assigned labels. The earlier human sentiment labels address another question.
- Trained a logistic baseline, a PyTorch BiLSTM and a partially fine-tuned FinBERT. Stored validation traces, test matrices, predictions and trained neural parameters. Replayed 300 model decisions on the 100 test titles using the live code.
- Built the four-section dashboard, blind review form, resampling audit and automated tests. Added draft report text and charts. Human validation and the author's reflection are pending.
- A useful result of the comparison was the gap between individual risk recall and exact agreement. FinBERT recovered more exposures but over-flagged many titles. Small test strata and subjectivity limit conclusions. The next evaluation should involve untouched dates and independent reviewers.

## Session 7, Dec 21, Codex

- Checked the Python and PyTorch requirement. Reimplemented the logistic baseline with PyTorch autograd, added a fixture comparing it with scikit-learn and saved the selected parameters. Predictions for all 1,000 titles, the three validation settings and the selected threshold were unchanged.
- Ran a frozen FinBERT control. Updating the last block improved agreement much more for sector than for risk. The comparison uses one seed and AI labels.
- A clean setup revealed a missing SOCKS dependency during model download. Added the HTTP client extra to the uv lockfile and verified loading the pinned checkpoint with an empty model cache.
- Expanded the paper's prior work, connected examples to the error analysis and added a code walkthrough. The student still needs to review the implementation and supply an independent reflection. No automated labeling is counted as human review.
