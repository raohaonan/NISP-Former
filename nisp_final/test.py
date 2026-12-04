"""Evaluate validation-selected checkpoints on their held-out test sets."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .dataset import Dataset
from .engine import Batches, epoch, summarize, write_csv, write_json
from .model import build_model


def evaluate_fold(data, number, args, device):
    checkpoint = args.checkpoint_root / f"fold_{number}" / "checkpoint_best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _, _, subjects = data.get_fold(number)
    model = build_model(device)
    model.load_state_dict(state["model"], strict=True)
    metrics, rows = epoch(model, Batches(data, args.batch_size, device), subjects, args.batch_size)
    return {"fold": number, "selected_epoch": state["epoch"], **metrics}, [
        {"fold": number, **row} for row in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), nargs="+", default=list(range(1, 6)))
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.cpu_threads) < 1 or len(set(args.fold)) != len(args.fold):
        parser.error("Use positive batch and thread counts and unique folds")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    data = Dataset(args.manifest, args.cache)
    results, predictions = [], []
    for number in args.fold:
        metrics, rows = evaluate_fold(data, number, args, device)
        results.append(metrics)
        predictions.extend(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "fold_results.csv", results)
    write_csv(args.output / "predictions.csv", predictions)
    keys = ("accuracy", "sensitivity", "specificity", "f1_positive")
    summary = {"folds": args.fold, "n_test_subjects": len(predictions),
               "fold_mean": {key: mean(row[key] for row in results) for key in keys},
               "pooled": summarize(predictions)}
    write_json(args.output / "test_summary.json", summary)
    print((args.output / "test_summary.json").read_text(), end="")


if __name__ == "__main__":
    main()
