"""Post-annotation category set comparison only. Never alter annotations."""
import argparse
from collections import Counter
import json

from ml.train.corpus import rows
from ml.train.labeling import ROOT, SOURCES
from scripts.ai_audit import OUT, QUEUE


def compare():
    reviews = {r["item"]: r for path in sorted((OUT/"audit").glob("*.jsonl")) for r in rows(path)}
    data = list(rows(ROOT/QUEUE))
    if len(reviews) != 600 or reviews.keys() != {r["item"] for r in data}:
        raise ValueError("Incomplete audit")
    known = {k: set(r["labels"]) for k, r in reviews.items() if "unknown" not in r["labels"]}
    votes = {r["group"]: r["votes"] for r in rows(ROOT/"events.jsonl") if r["group"] in reviews}
    output = dict(n=len(reviews), uncertain=sum(r["uncertain"] for r in reviews.values()),
                  known_categories=len(known), counts=Counter(k for labels in known.values() for k in labels),
                  relevance=Counter(r["relevance"] for r in reviews.values()), sources={})
    for s in SOURCES:
        pairs = [(set(votes[k][s]), labels) for k, labels in known.items() if votes[k][s]]
        output["sources"][s] = dict(comparable=len(pairs), abstained=len(known)-len(pairs),
                                     different=sum(a != b for a,b in pairs),
                                     disjoint=sum(not a & b for a,b in pairs))
    print(json.dumps(output), flush=True)
    (OUT/"coverage.json").write_text(json.dumps(output, indent=2))
    return data, known


def second(data, known):
    from ml.train.semantic import TOPICS, vectors, NLI, NLI_REV
    import numpy as np
    scores = []
    for i in range(0, len(data), 50):
        batch = data[i:i+50]
        scores.extend(vectors([r["headline"] for r in batch for _ in TOPICS],
                              list(TOPICS.values())*len(batch)).reshape(len(batch), -1))
    pred = {r["item"]: list(TOPICS)[np.argmax(v)] for r,v in zip(data, scores)}
    result = dict(model=NLI, revision=NLI_REV, known=len(known),
                  top_one_in_set=sum(pred[k] in labels for k,labels in known.items()),
                  by_class={k: [sum(pred[i] == k for i in known if k in known[i]),
                                sum(k in v for v in known.values())] for k in TOPICS})
    print(result)
    (OUT/"second.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true")
    if parser.parse_args().second:
        second(*compare())
    else:
        compare()
