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
