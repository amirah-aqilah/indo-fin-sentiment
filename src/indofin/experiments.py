"""Run all training experiments, then evaluate.

    uv run python -m indofin.experiments            # everything
    uv run python -m indofin.experiments --only indobert_ft

Experiments
-----------
indobert_ft       full fine-tune of IndoBERT-base on all LLM-labeled headlines
indobert_frozen   linear probe: encoder frozen, only the classifier head trains.
                  Answers "does fine-tuning the transformer matter, or are
                  pretrained embeddings enough?"
indobert_frac10/25/50
                  full fine-tune on 10/25/50% of the training data.
                  Learning curve: how many LLM labels are worth paying for?
"""

from __future__ import annotations

import argparse
import subprocess
import sys

EXPERIMENTS = {
    "indobert_ft": [],
    "indobert_frozen": ["--freeze-encoder", "--lr", "1e-3", "--epochs", "8", "--patience", "3"],
    "indobert_frac10": ["--train-frac", "0.10", "--epochs", "8", "--patience", "3"],
    "indobert_frac25": ["--train-frac", "0.25", "--epochs", "6"],
    "indobert_frac50": ["--train-frac", "0.50"],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", choices=list(EXPERIMENTS))
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()
    for name in args.only or EXPERIMENTS:
        print(f"\n===== {name} =====", flush=True)
        cmd = [sys.executable, "-m", "indofin.train", "--run-name", name, *EXPERIMENTS[name]]
        subprocess.run(cmd, check=True)
    if not args.skip_eval:
        subprocess.run([sys.executable, "-m", "indofin.evaluate"], check=True)


if __name__ == "__main__":
    main()
