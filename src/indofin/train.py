"""Fine-tune IndoBERT for 3-class headline sentiment, in plain PyTorch.

    uv run python -m indofin.train

Saves the best epoch (by val macro-F1) to models/indobert_ft/, plus
history.json (loss and F1 per epoch) for the training-curve plot.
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

from indofin.config import DATA, DEFAULT_BASE_MODEL, FINETUNED, ID2LABEL, LABEL2ID, LABELS, SEED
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
    print(f"device={device}  train={len(train_df)}  val={len(val_df)}  model={args.model_name}")

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
    ).to(device)

    collate = make_collate(tok, args.max_len)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(HeadlineDataset(train_df), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, generator=g)
    val_loader = DataLoader(HeadlineDataset(val_df), batch_size=args.batch_size * 2, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        if val_f1 > best_f1:  # keep only the best epoch
            best_f1 = val_f1
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"saved best model (val F1 {best_f1:.4f}) to {out_dir}")
    return {"best_val_macro_f1": best_f1, "history": history}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-name", default=DEFAULT_BASE_MODEL)
    p.add_argument("--out", default=str(FINETUNED))
    p.add_argument("--train", type=Path, default=SPLITS / "train.csv")
    p.add_argument("--val", type=Path, default=SPLITS / "val.csv")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--seed", type=int, default=SEED)
    return p


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
