"""Train NISP-Former and select checkpoints with the validation set."""

import argparse
import json
from pathlib import Path

import torch

from .dataset import Dataset
from .engine import Batches, epoch, seed_all, write_json
from .model import build_model


def train_fold(data, number, args, device):
    train, validation, _ = data.get_fold(number)
    folder = args.output / f"fold_{number}"
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed + number - 1)
    model = build_model(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.005, momentum=.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    batches = Batches(data, max(args.batch_size, args.eval_batch_size), device)
    best_score = None
    for epoch_number in range(1, args.epochs + 1):
        training, _ = epoch(model, batches, train, args.batch_size, optimizer, args.precision == "bf16")
        scheduler.step()
        metrics, _ = epoch(model, batches, validation, args.eval_batch_size)
        score = metrics["accuracy"], metrics["f1_positive"]
        if best_score is None or score > best_score:
            best_score = score
            selected_epoch = epoch_number
            torch.save({"model": model.state_dict(), "epoch": selected_epoch, "validation": metrics},
                       folder / "checkpoint_best.pt")
            write_json(folder / "validation.json", {"fold": number, "selected_epoch": selected_epoch, **metrics})
        record = {"fold": number, "epoch": epoch_number, "train": training,
                  "validation": metrics, "selected_epoch": selected_epoch}
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Per-subject cache, usually <preprocess-output>/subjects")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), nargs="+", default=list(range(1, 6)))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=10)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = torch.device(args.device)
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.cpu_threads) < 1:
        parser.error("Epoch, batch and thread counts must be positive")
    if len(set(args.fold)) != len(args.fold):
        parser.error("Each requested fold must be unique")
    if device.type != "cuda" and args.precision == "bf16":
        parser.error("Use --precision fp32 on CPU")
    torch.set_num_threads(args.cpu_threads)
    data = Dataset(args.manifest, args.cache)
    for number in args.fold:
        train_fold(data, number, args, device)


if __name__ == "__main__":
    main()
