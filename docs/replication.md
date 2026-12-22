# IndoFin study guide

## Reproduce the analysis

Start at the repository root. The ZIP includes the offline demo in dist/IndoFin_Study.html. Open it in a browser and select Test headlines. The model menu compares the three main models. Clicking a cell in the confusion matrix opens the corresponding articles. The fourth training run is a controlled comparison, reported separately.

| Question | Command or location | Evidence |
|---|---|---|
| What did each publisher contribute? | data/english/study.csv | ID, source, date, URL, English text and the original Indonesian where applicable |
| How did the analysis evolve? | git log --oneline --reverse | Data collection, initial sentiment study, routing, 1,000-title corpus, trained models, evaluation and controls |
| Which claims concern older work? | docs/agent_log.md | The historical human labels concerned sentiment. The newer risk task uses AI labels. |
| How do I run one example? | bash run.sh | Open Test headlines and enter an English title. New predictions run locally. |
| How do I reproduce the main results? | bash run.sh audit | Recompute precision, recall, F1, confusion matrices and paired intervals from saved decisions. |
| How do I repeat training? | bash run.sh train | Fit all three models and the frozen control, then rebuild the audit and plots. |
| How do I check delivered predictions? | bash run.sh verify | Reproduce three outputs for each of 100 held-out titles. |
| How do I inspect the frozen control? | results/study/FrozenFinBERT.json | Validation history, best threshold and epoch, scores for both halves and all predictions |
| How do I run automated checks? | bash run.sh test | Python tests and JavaScript tests if Node.js is installed |

## Code walkthrough

1. In src/indofin/study.py, load_frame checks unique article IDs, URLs, labels and split sizes. labels returns a vector of sector indices and a matrix with six risk columns. A zero row means no specific exposure. The topic never enters training.
2. vectorizer fits the TF-IDF vocabulary only to training titles. In linear.py, LinearModel fits a multinomial sector classifier and six binary risk classifiers. PyTorch computes the logits, balanced loss and gradients. SciPy supplies L-BFGS to update the coefficients. The tests use scikit-learn as a numerical check.
3. BiLSTM uses a training-only vocabulary. Packed sequences keep padding out of the recurrence. Temporal max pooling produces a 96-dimensional vector. FinBERT instead averages contextual token vectors over non-padding positions. Both models use two output layers.
4. train_net adds weighted cross-entropy to weighted binary cross-entropy. The softmax gives a single sector. Independent sigmoid probabilities permit several risks or none. choose selects a shared threshold per model on validation data. No threshold is fitted on test results.
5. audit.py reuses saved predictions and draws the same headline IDs for every model in each paired bootstrap sample. Sampling within each half preserves the original mix. Intervals describe headline sampling, excluding other uncertainties such as initialization and reference label error.

## Interpreting results in class

The simplest model matched the complete sector and risk set on 52 of 100 headlines. FinBERT did so on 41 but detected 69 of 81 reference risks. The two outcomes measure different things. Adding one extra unsupported risk ruins an exact match even if the other flags are right.

The frozen control tests whether training block 12 matters. The experiment holds the data, initial checkpoint, seed, dropout, number of epochs and output-layer learning rate fixed. It selects each threshold on the same validation grid. With the full encoder frozen, sector macro F1 was 0.512 and risk F1 was 0.663. Updating the final block gave 0.747 and 0.678. One seed and a small, partly selected sample limit generalization.

For a concrete example, search for “intervene in bond market” in Test headlines. In ANTARA article 415573, all three main models recognized market exposure. Only the partially fine-tuned model added liquidity. An analyst would need more evidence before concluding the market faced a liquidity problem.

## Scope

The system classifies news exposure. No subsequent financial outcome was measured. The test split contains original English articles only, so accuracy on machine translations is unknown. A future study should reserve later events, keep reports of a single event together, and obtain independent judgments before inspecting predictions.
