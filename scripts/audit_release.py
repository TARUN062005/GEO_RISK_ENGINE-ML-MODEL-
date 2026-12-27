"""Aggregate only. Never read final exam rows."""
from collections import Counter
import json
import re
from itertools import islice
from urllib.parse import urlparse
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
    # Restore source metadata from the same pre-holdout prefix as validate_candidates.
    lookup = {r["item"]:r for data in splits.values() for r in data}
    for source in ("marine", "security", "targeted", "events"):
        with (ROOT.parent/"review_queue/frozen-v1"/(source+".jsonl")).open(encoding="utf8") as stream:
            for record in map(json.loads, islice(stream, 51671)):
                row = lookup.get(record.get("item") or record.get("event_id"))
                if row is None:
                    continue
                row["canonical_url"] = record.get("url") or record.get("source_url")
                row["event_group"] = record.get("group") or row.get("event_group")
                row["event_ids"] = record.get("gdelt_event_ids") or []
                row["observed"] = record.get("observed") or record.get("published")
    by_title = {r["normalized"]:r for r in splits["train"]}
    for pool in ("archival-approved", "prospective-approved"):
        with (ROOT/(pool+".jsonl")).open(encoding="utf8") as stream:
            for source in map(json.loads, stream):
                row = by_title.get(title(source["headline"]))
                if row:
                    for key in ("canonical_url", "published_utc", "publication_date", "event_group"):
                        if source.get(key):
                            row[key] = source[key]
    for name, data in splits.items():
        domains = Counter(urlparse(r.get("canonical_url") or r.get("url") or "").hostname for r in data)
        dates = [re.sub(r"[^0-9]", "", str(r.get("observed") or r.get("publication_date") or r.get("published_utc")))[:8] for r in data
                 if r.get("observed") or r.get("publication_date") or r.get("published_utc")]
        print(name, "domains", len(domains), domains.most_common(3),
              "missing group", sum(not r.get("event_group") for r in data),
              "observed or published", len(dates), min(dates,default=None), max(dates,default=None))
    for a, b in combinations(splits, 2):
        left, right = splits[a], splits[b]
        def values(group, key):
            return {r[key] for r in group if r.get(key)}
        def event_ids(group):
            return {key for row in group for key in row.get("event_ids", [])}
        print("shared GDELT IDs", len(event_ids(left) & event_ids(right)))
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
