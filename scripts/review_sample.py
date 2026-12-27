"""Create a disjoint stratified review queue from pending machine suggestions."""
import argparse
from collections import Counter
import json
from random import Random

from ml.train.corpus import LABELS, rows
from scripts.gdelt_weak_labels import QUEUE


def sample(data, size=1500):
    rng = Random(42)
    rng.shuffle(data)
    pools = {k: [r for r in data if k in r["suggested_labels"]] for k in LABELS}
    order = sorted(LABELS, key=lambda k: len(pools[k]))
    seen = set()
    result = []
    while len(result) < size:
        start = len(result)
        for k in order:
            while pools[k]:
                r = pools[k].pop()
                if r["event_id"] in seen:
                    continue
                seen.add(r["event_id"])
                result.append(dict(r, review_bucket=k))
                break
            if len(result) == size:
                break
        if start == len(result):
            raise ValueError("Insufficient unique candidates")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1500)
    args = parser.parse_args()
    chosen = sample(list(rows(QUEUE/"global.jsonl")), args.count)
    counts = Counter(r["review_bucket"] for r in chosen)
    print(counts)
    if any(counts[k] < 50 for k in LABELS):
        raise SystemExit("Insufficient examples in at least one bucket")
    with (QUEUE/"priority.jsonl").open("x", encoding="utf8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False)+"\n")
