"""Batch inference helpers for Hugging Face sequence classifiers."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from indofin.config import LABELS


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _canonical(name: str) -> str | None:
    n = name.lower()
    for lab in LABELS:
        if n.startswith(lab[:3]):  # pos / neu / neg
            return lab
    return None


class HFClassifier:
    """Wraps a fine-tuned or off-the-shelf model and returns probabilities in LABELS order."""

    def __init__(self, path: str, max_len: int = 64, label_map: dict[str, str] | None = None):
        self.device = pick_device()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self.max_len = max_len
        id2label = self.model.config.id2label
        mapped = {}
        for i, name in id2label.items():
            lab = (label_map or {}).get(name) or _canonical(name)
            if lab is None:
                raise ValueError(f"can't map model label {name!r}; pass label_map")
            mapped[int(i)] = lab
        # column order to reorder model outputs into LABELS order
        self._order = [next(i for i, l in mapped.items() if l == lab) for lab in LABELS]

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        out = []
        texts = list(texts)
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i : i + batch_size], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            out.append(torch.softmax(logits, -1)[:, self._order].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def predict(self, texts, batch_size: int = 64) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts, batch_size).argmax(1)]
