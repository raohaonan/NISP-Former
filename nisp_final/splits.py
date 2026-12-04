"""Build subject-level five-fold train, validation and test manifests."""

import argparse
import csv
import json
from pathlib import Path
import random

from .dataset import validate_manifest


def read_labels(path):
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            subject, label = row["subject"].strip(), int(row["label"])
            if subject in labels and labels[subject] != label:
                raise ValueError(f"Conflicting labels for {subject}")
            labels[subject] = label
    return labels


def outer_tests(labels, seed, balanced):
    groups = [sorted(s for s, label in labels.items() if label == c) for c in (0, 1)]
    minimum = min(map(len, groups))
    if minimum < 5:
        raise ValueError("At least five subjects per class are needed")
    rng = random.Random(seed)
    tests = [[] for _ in range(5)]
    for group in groups:
        rng.shuffle(group)
        for i, subject in enumerate(group[:minimum] if balanced else group):
            tests[i % 5].append(subject)
    return tests


def create_manifest(labels, tests, *, task, seed=42, validation_fraction=0.2, outer_source):
    if len(tests) != 5 or not 0 < validation_fraction < 1:
        raise ValueError("Expected five test sets and a fraction strictly between zero and one")
    folds = []
    for number, test in enumerate(tests, 1):
        if len(test) != len(set(test)) or not set(test) <= set(labels):
            raise ValueError(f"Invalid test membership in fold {number}")
        remaining = set(labels) - set(test)
        rng = random.Random(seed + number - 1)
        validation = []
        for c in (0, 1):
            subjects = sorted(s for s in remaining if labels[s] == c)
            if len(subjects) < 2:
                raise ValueError(f"Cannot split class {c} in fold {number}")
            rng.shuffle(subjects)
            count = min(len(subjects) - 1, max(1, round(len(subjects) * validation_fraction)))
            validation.extend(subjects[:count])
        folds.append({"fold": number, "train": sorted(remaining - set(validation)),
                      "validation": sorted(validation), "test": sorted(test)})
    manifest = {
        "task": task, "outer_test_source": outer_source, "inner_split_seed": seed,
        "inner_validation_fraction": validation_fraction,
        "subjects": [{"subject": s, "label": labels[s]} for s in sorted(labels)], "folds": folds,
    }
    validate_manifest(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, required=True, help="CSV with subject and label columns")
    parser.add_argument("--task", choices=("diagnosis", "sex"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    outer = parser.add_mutually_exclusive_group()
    outer.add_argument("--outer-manifest", type=Path, help="Reuse supplied outer test IDs")
    outer.add_argument("--balanced-test", action="store_true", help="Use equal class counts in each test fold")
    args = parser.parse_args()
    labels = read_labels(args.subjects)
    if args.outer_manifest:
        original = json.loads(args.outer_manifest.read_text())
        tests = [fold["test"] for fold in sorted(original["folds"], key=lambda fold: fold["fold"])]
        source = original.get("outer_test_source", args.outer_manifest.name)
    else:
        tests = outer_tests(labels, args.seed, args.balanced_test)
        source = "Seeded class-balanced split" if args.balanced_test else "Seeded stratified split"
    manifest = create_manifest(labels, tests, task=args.task, seed=args.seed,
                               validation_fraction=args.validation_fraction, outer_source=source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
