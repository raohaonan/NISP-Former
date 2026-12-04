"""Shared batches, loss and metrics for training and evaluation."""

import csv
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import torch
from torch.nn import functional as F

from .dataset import FRAMES, SPATIAL_SHAPE, load_subject
from .model import frame_average, reset


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class Batches:
    def __init__(self, dataset, size, device):
        self.dataset = dataset
        self.device = torch.device(device)
        pinned = self.device.type == "cuda"
        shape = (size, FRAMES, *SPATIAL_SHAPE)
        self.bold = torch.empty(shape, dtype=torch.float32, pin_memory=pinned)
        self.gate = torch.empty(shape, dtype=torch.uint8, pin_memory=pinned)

    def load(self, subjects):
        for i, subject in enumerate(subjects):
            bold, gate = load_subject(self.dataset.cache / subject)
            np.copyto(self.bold[i].numpy(), bold)
            np.copyto(self.gate[i].numpy(), gate)
        n = len(subjects)
        target = torch.tensor([self.dataset.labels[s] for s in subjects], device=self.device)
        return (self.bold[:n].to(self.device, non_blocking=True),
                self.gate[:n].to(self.device, non_blocking=True), target)


def summarize(rows):
    labels = [r["label"] for r in rows]
    predicted = [r["prediction"] for r in rows]
    tn, fp, fn, tp = [int(n) for n in confusion_matrix(labels, predicted, labels=[0, 1]).ravel()]
    return {"n": len(rows), "accuracy": (tp + tn) / len(rows),
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "f1_positive": float(f1_score(labels, predicted, zero_division=0)),
            "auroc": float(roc_auc_score(labels, [r["score1"] for r in rows])) if len(set(labels)) == 2 else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def epoch(model, data, subjects, batch_size, optimizer=None, use_bf16=False):
    training = optimizer is not None
    model.train(training)
    order = np.random.permutation(subjects).tolist() if training else list(subjects)
    rows, total_loss = [], 0.
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for first in range(0, len(order), batch_size):
            batch = order[first:first + batch_size]
            x, gate, y = data.load(batch)
            reset(model)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=use_bf16 and training):
                out = frame_average(model, x, gate)
            out = out.float()
            loss = F.mse_loss(out, F.one_hot(y, 2).float())
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite cross-frame loss")
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(batch)
            pred = out.detach().argmax(1).cpu().tolist()
            scores = out.detach().softmax(1)[:, 1].cpu().tolist()
            for sid, label, guess, score in zip(batch, y.cpu().tolist(), pred, scores, strict=True):
                rows.append({"subject": sid, "label": label, "prediction": guess, "score1": score})
            reset(model)
    return {**summarize(rows), "loss": total_loss / len(rows), "seconds": time.perf_counter()-start}, rows


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
