"""Fine-tune a BERT-style encoder for 3-class headline sentiment, in plain PyTorch.

    uv run python -m indofin.train                          # full fine-tune of IndoBERT
    uv run python -m indofin.train --freeze-encoder         # linear probe (encoder frozen)
    uv run python -m indofin.train --train-frac 0.25        # learning-curve point

Each run saves the best epoch (by val macro-F1) to models/<run-name>/ along
with history.json (per-epoch loss / F1) and run_config.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from indofin.config import DATA, DEFAULT_BASE_MODEL, ID2LABEL, LABEL2ID, LABELS, MODELS, SEED
from indofin.predict import pick_device

SPLITS = DATA / "splits"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class HeadlineDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.texts = df["headline"].tolist()
        self.labels = [LABEL2ID[l] for l in df["label"]]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


def make_collate(tok, max_len):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    return collate


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float]:
    model.eval()
    losses, preds, gold = [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        losses.append(out.loss.item())
        preds += out.logits.argmax(-1).tolist()
        gold += batch["labels"].tolist()
    return float(np.mean(losses)), f1_score(gold, preds, average="macro", labels=list(range(len(LABELS))))


def train(args) -> dict:
    set_seed(args.seed)
    device = pick_device()
    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)
    if args.train_frac < 1.0:
        train_df = (train_df.groupby("label", group_keys=False)
                    .apply(lambda g: g.sample(frac=args.train_frac, random_state=args.seed)))
    print(f"device={device}  train={len(train_df)}  val={len(val_df)}  model={args.model_name}")

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    ).to(device)

    if args.freeze_encoder:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("classifier", "score", "pre_classifier"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"trainable params: {n_trainable:,} / {sum(p.numel() for p in model.parameters()):,}")

    collate = make_collate(tok, args.max_len)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(HeadlineDataset(train_df), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, generator=g)
    val_loader = DataLoader(HeadlineDataset(val_df), batch_size=args.batch_size * 2, collate_fn=collate)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    out_dir = Path(args.out) if args.out else MODELS / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1, bad_epochs = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            run_loss.append(loss.item())
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(run_loss[-20:]):.4f}")
        val_loss, val_f1 = evaluate(model, val_loader, device)
        rec = {"epoch": epoch, "train_loss": float(np.mean(run_loss)), "val_loss": val_loss,
               "val_macro_f1": val_f1, "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"epoch {epoch}: train_loss {rec['train_loss']:.4f}  val_loss {val_loss:.4f}  val_F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update({"n_train": len(train_df), "n_trainable_params": n_trainable,
                "best_val_macro_f1": best_f1, "device": str(device)})
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved best model (val F1 {best_f1:.4f}) to {out_dir}")
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-name", default=DEFAULT_BASE_MODEL)
    p.add_argument("--run-name", default="indobert_ft")
    p.add_argument("--out", default=None, help="output dir (default models/<run-name>)")
    p.add_argument("--train", type=Path, default=SPLITS / "train.csv")
    p.add_argument("--val", type=Path, default=SPLITS / "val.csv")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=SEED)
    return p


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
