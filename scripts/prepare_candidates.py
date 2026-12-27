"""Combine independent weak signals for review, never for production targets."""
import argparse
import json
from collections import Counter
from pathlib import Path

from ml.train.corpus import rows
from ml.train.labeling import annotate
from scripts.gdelt_weak_labels import QUEUE


def candidates(paths):
    for path in paths:
        for row in rows(path):
            yield annotate(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=QUEUE/"candidates.jsonl")
    args = parser.parse_args()
    data = list(candidates(args.files))
    print(len(data), "observations", Counter(k for r in data for k in r["suggested_labels"]))
    with args.out.open("x", encoding="utf8") as out:
        for r in data:
            out.write(json.dumps(r, ensure_ascii=False)+"\n")
