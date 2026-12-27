"""Aggregate only. Never read final exam rows."""
from collections import Counter
import json
from itertools import combinations
from sklearn.feature_extraction.text import CountVectorizer

from scripts.release_eval import ROOT
from scripts.validate_candidates import title, digest, read_index


def main():
    splits = {}
    protected = read_index(ROOT / "holdout-hashes.json")
    for name, paths in {
        "train": ["colab-deberta-3309/train_expanded"],
        "dev": ["kaggle-train-only/dev", "qualification-205/dev"],
        "cal": ["kaggle-train-only/calibration", "qualification-205/calibration"],
        "reserve": ["qualification-205/reserve"]
    }.items():
        data = []
        for path in paths:
            with (ROOT / (path + ".jsonl")).open(encoding="utf8") as stream:
                data.extend(map(json.loads, stream))
        for r in data:
            r["normalized"] = title(r["headline"])
        splits[name] = data
        print(name, len(data), Counter(l for r in data for l in r["labels"]),
              Counter(r.get("review_source") for r in data),
              "publisher coverage", sum(bool(r.get("publisher")) for r in data),
              "no event id", sum(not r.get("event_group") for r in data),
              "holdout title matches", sum(digest(r["normalized"]) in protected["headline"] for r in data))
    for a, b in combinations(splits, 2):
        left, right = splits[a], splits[b]
        def values(group, key):
            return {r[key] for r in group if r.get(key)}
        matrix = CountVectorizer(analyzer="char", ngram_range=(3, 3), binary=True
                                 ).fit_transform(r["normalized"] for r in left+right)
        x, y = matrix[:len(left)], matrix[len(left):]
        nx, ny = x.sum(1).A1, y.sum(1).A1
        near = 0
        for i in range(0, len(left), 128):
            overlap = (x[i:i+128] @ y.T).toarray()
            near += (2*overlap > .90*(nx[i:i+128,None]+ny)).sum()
        print(a, b, {k: len(values(left,k) & values(right,k))
                     for k in ("normalized", "item", "event_group", "canonical_url")}, "Dice>.9", near)


if __name__ == "__main__":
    main()
