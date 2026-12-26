"""Measure agreement with weak suggestions, never production performance."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from ml.train.corpus import LABELS, rows
from ml.train.text_trainer import estimator, evaluate

if __name__ == "__main__":
    path = Path("data/review_queue/global.jsonl")
    data = list(rows(path))
    # Prefer rare classes on ties to retain examples. This introduces selection bias.
    frequencies = Counter(k for r in data for k in r["suggested_labels"])
    y = [min(r["suggested_labels"], key=lambda k: frequencies[k]) for r in data]
    if set(y) != set(LABELS):
        raise SystemExit("Missing suggested classes")
    x = [r["raw_text"] for r in data]
    a,b,c,d = train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
    scores = evaluate(estimator().fit(a,c), c, b, d)
    report = dict(production_eligible=False, target="weak suggestion agreement only",
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  counts=Counter(y), training=len(a), holdout=len(b), scores=scores)
    print(len(a),len(b),scores["macro_f1"],scores["brier"],scores["baseline_brier"])
    path.with_name("diagnostic.json").write_text(json.dumps(report,indent=2),encoding="utf8")
