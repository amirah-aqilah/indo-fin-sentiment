# IndoFin | Financial news in Indonesia

Does a fine-tuned financial language model identify the right sector and risk exposures more reliably than logistic regression? This course project compares three classifiers using 1,000 English headlines. It supports news review. It does not predict a loss or an event. Independent student work, unaffiliated with the publishers and without OJK endorsement.

## Start here

[Open the interactive dashboard](https://indofin-news.amirahpersonal1.chatgpt.site/) · [Compare models](https://indofin-news.amirahpersonal1.chatgpt.site/#test) · [Data sources](https://indofin-news.amirahpersonal1.chatgpt.site/IndoFin_Data_Sources.pdf)

The public dashboard covers a fixed sample from March 2025 to December 2026. Choose a sector or topic, open a headline to see its source, or inspect the 100 test examples. Scores measure agreement with AI labels pending independent review. For new headlines, run the Python app below.

**Offline.** In the submission ZIP, open dist/IndoFin_Study.html in a browser. It contains all saved classifications, evaluation scores and interactive confusion matrices. A Git checkout generates it with bash run.sh export.

**Code and results.** The [replication guide](docs/replication.md) maps the report to source files, training commands, plots and a worked example. The three main models run in PyTorch. A fourth run freezes FinBERT as an experimental control.

## Run the demo

Install [uv](https://docs.astral.sh/uv/). Clone this repository or extract the ZIP. Open a terminal in the project folder. Use Python 3.13 to match the experiment.

    bash run.sh

Open http://127.0.0.1:7860. Stop with Control+C. On macOS, Start-IndoFin.command also starts the app and finds a free port. On Windows PowerShell, use these commands in the project folder.

    uv sync --locked --python 3.13
    $env:PYTHONPATH = "$PWD/src"
    uv run --frozen python -m indofin.app

The dashboard uses saved predictions. Under Test headlines, select a model and click a sector error or a risk count to inspect the stories. Next example reads stored results. Compare models processes new English text locally. On first use the baseline rebuilds the TF-IDF vocabulary on training rows and loads fitted PyTorch parameters, and Transformers downloads the pinned ProsusAI/finbert checkpoint (about 420 MB). A missing checkpoint disables live FinBERT only. The two unused sentiment classifier parameters are expected. The GitHub checkout stores the fine-tuned block and heads in eight numbered parts under `results/study/FinBERT.parts/`. The loader assembles them in memory and verifies the SHA-256 digest. Local training and the course ZIP use a single `results/study/FinBERT.pt` file, which takes precedence. No API key required.

    bash run.sh export
    bash run.sh test
    bash run.sh train
    bash run.sh train --only BiLSTM
    bash run.sh train --only FrozenFinBERT
    bash run.sh audit

Export writes two self-contained pages to dist. Keep the files together. Open IndoFin_Review.html first for a blind review. IndoFin_Study.html works offline on the 1,000 saved titles. Training updates the selected checkpoints, evaluation and plots. Restart the server after training. Tests run pytest and, when Node.js is available, node --test. To check the saved outputs against fresh inference on all 100 test headlines, run the following after setup with access to the base checkpoint.

    bash run.sh verify

## Independent review

Use /label in the local app or IndoFin_Review.html before opening model outputs. Read the title alone. Pick one sector (1 to 9), select every supported risk (Q W E R T Y) or No clear risk (U), then press Enter. Skip uncertain items and return with Next blank. Save the CSV at 50 and 100. Keep a copy outside the browser. Resume CSV restores it. No data leaves the browser through these controls.

Under Test headlines, Import labels recomputes metrics on matching reviewed items only. Use AI labels restores the initial references. For an audit using a full review, run the following with the exported file path.

    bash run.sh audit --review IndoFin_labels_100.csv > reviewed_scores.json

Analyst flags, notes and edits in the archive stay separate from test references. Export CSV in the archive downloads the filtered stories. It is a different file from the blind review CSV.

## Data and references

[data/english/study.csv](data/english/study.csv) is the frozen modeling dataset. Each row contains a source URL, date, ID, English headline, original Indonesian title where applicable, sector, topic, risks, position and split. All 1,000 URLs and case-insensitive titles are unique. Publication dates range from March 19, 2025 to December 15, 2026.

* 900 English titles from [ANTARA](https://en.antaranews.com/), selected from financial and economic tag archives including [OJK](https://en.antaranews.com/tag/ojk), [banking](https://en.antaranews.com/tag/banking) and [rupiah](https://en.antaranews.com/tag/rupiah).
* 100 AI translations from [CNBC Indonesia Market](https://www.cnbcindonesia.com/market). Source text is preserved. Human sentiment judgments in the historical Indonesian project do not cover the new tasks.
* Codex assigned all sector, editorial topic and risk references. These labels are provisional. No human validation of these tasks has been completed. See [label guide](docs/english_labels.md) and [agent log](docs/agent_log.md). News titles belong to their publishers.

The original 543 ANTARA rows supplied the fixed test IDs in data/english/review.csv. Positions 0 to 49 form the random half. Positions 50 to 99 emphasize less common preliminary risk categories. Development includes 357 further English titles and 100 translations in addition to the remaining 443 original titles. From the 900 development rows, scikit-learn train_test_split reserved 100 for validation with stratify=sector and random_state=42. The other 800 train each classifier. Titles alone are inputs. Dates, IDs, publisher, reference tags and split are excluded.

Earlier experiments inspected errors on this same test pool. The AI labels underwent revisions. Similar events occur across splits. The results measure exploratory agreement on a selected sample. They do not establish performance on a new period, translated headlines or professional judgments.

## Experiment and results

The [training module](src/indofin/study.py) sets seed 42. Logistic regression combines TF-IDF word and character features and class balancing. The [linear model](src/indofin/linear.py) uses PyTorch autograd with the SciPy L-BFGS solver. Scikit-learn supplies text features and evaluation metrics. The PyTorch BiLSTM trains from scratch. PyTorch FinBERT caches the frozen prefix and updates transformer block 12 and both output heads. Neural losses sum inverse square-root weighted sector cross-entropy and risk BCE with positive weights equal to the square root of the negative-to-positive ratio. Truncation is 40 tokens. AdamW uses batches of 32 and gradient clipping at 1. Validation selects C or checkpoint and a common risk threshold per model by the mean of both macro F1 scores. The baseline tries C in {0.5, 2, 8}. Each threshold search covers 0.10 through 0.70 in 0.05 steps.

| Model | Sector macro F1 | Risk macro F1 | Exact risk set | Both correct | Missed flags | False flags |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | .750 | .663 | 64/100 | 52/100 | 21 | 29 |
| BiLSTM | .562 | .517 | 48/100 | 35/100 | 41 | 24 |
| FinBERT | .747 | .678 | 52/100 | 41/100 | 12 | 48 |

Each JSON in results/study named after a model stores its validation history, selected settings, per-class precision, recall, F1, support, confusion matrices and predictions. Sector matrices use alphabetic order, reference rows and predicted columns. Risk matrices use the order in study.RISKS and [[TN,FP],[FN,TP]]. Undefined class scores count as zero. Only the test split supports the comparisons. Both flags on one article count separately. The database includes seven test stories with several risks.

[Audit](src/indofin/audit.py) uses 5,000 paired draws with replacement within the two halves, retaining the same 50/50 mix. The FinBERT minus logistic regression 95% percentile intervals include zero for both tasks. The study does not resolve a winner. The [validation chart](results/study/selection.png) and [flag counts](results/study/workload.png) come from the saved JSON.

### Frozen encoder comparison

The frozen control uses the same initial checkpoint, seed, seven training epochs, data, output heads and threshold grid. It skips updates to block 12. Only the output layers learn. Sector macro F1 rises from .512 to .747 and risk macro F1 from .663 to .678 when the final block is trainable. The control appears in Figure 1 and section 4.2 of the report. See [control results](results/study/FrozenFinBERT.json). The dashboard focuses on the three primary models.

## Prior work and source code

* [Jørgensen et al. (2023)](https://aclanthology.org/2023.findings-eacl.66/) use a hierarchy of headline topics in MultiFin. IndoFin separates the primary sector from a set of financial risk exposures.

* [Zhou et al. (2016)](https://aclanthology.org/C16-1329/) combine a bidirectional LSTM with two-dimensional pooling. IndoFin uses temporal max pooling.
* [Devlin et al. (2019)](https://aclanthology.org/N19-1423/) describe BERT pretraining. [Araci (2019)](https://arxiv.org/abs/1908.10063) studies financial sentiment. IndoFin adapts the [ProsusAI checkpoint](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) for sector and risk.
* Historical experiments are preserved for the Git record. The /sentiment page, results outside results/study, routing.py, train.py and docs/labeling_guidelines.md concern earlier versions. The new study uses study.py, demo.py, audit.py, verify.py and figures.py. The original package name is retained for compatibility.
