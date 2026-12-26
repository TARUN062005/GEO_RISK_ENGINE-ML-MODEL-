"""Train and test machine-supervised candidates. No human review fields or production writes."""
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from ml.train.corpus import LABELS, rows
from ml.train.text_trainer import estimator, evaluate, gate
from ml.train.intensity_trainer import train
from ml.scoring import IntensityInput, extract_intensity_features, count_high_severity_keywords

QUEUE = Path("data/review_queue/global.jsonl")
OUT = Path("data/candidate-automated")


def prepare(records):
    data = list(records)
    counts = Counter(k for r in data for k in r["suggested_labels"])
    seen = set()
    for r in data:
        title = " ".join(r["raw_text"].casefold().split())
        if (not title or title in seen or r.get("domain") != "headline"
                or r.get("review_source") != "gdelt-weak" or r.get("source") != "gdelt"
                or r.get("suggested_intensity") not in (0,1)
                or not r["suggested_labels"] or not set(r["suggested_labels"]) <= set(LABELS)):
            raise ValueError("Invalid or duplicate automated example")
        seen.add(title)
        yield dict(event_id=r["event_id"], text=r["raw_text"], url=r["source_url"],
                   target=min(r["suggested_labels"], key=lambda k: counts[k]),
                   intensity=r["suggested_intensity"], provenance="machine-weak-v1")


def run():
    data = list(prepare(rows(QUEUE)))
    labels = [r["target"] for r in data]
    counts = Counter(labels)
    if len(data)<1500 or min(counts[k] for k in LABELS)<50:
        raise ValueError("Insufficient automated coverage")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"examples.jsonl").open("w", encoding="utf8") as f:
        for r in data:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    a,b=train_test_split(data,stratify=labels,test_size=.2,random_state=42)
    x,y=[r["text"] for r in a],[r["target"] for r in a]
    model=estimator().fit(x,y)
    metrics=evaluate(model,y,[r["text"] for r in b],[r["target"] for r in b])
    (OUT/"text_classifier_v1.pkl").write_bytes(pickle.dumps(model))
    print("Classifier agreement",metrics["macro_f1"],flush=True)
    from ml.ner import extract_locations
    def features(records):
        texts=[r["text"] for r in records]
        scores=model.predict_proba(texts)
        return np.array([extract_intensity_features(IntensityInput(
            model.classes_[p.argmax()],float(p.max()),len(extract_locations(t).entities),
            len(t),count_high_severity_keywords(t))) for t,p in zip(texts,scores)])
    intensity_path=OUT/"intensity_lr.pkl"
    train(features(a),np.array([r["intensity"] for r in a]),intensity_path)
    intensity=pickle.loads(intensity_path.read_bytes())
    pred=intensity.predict_proba(features(b))[:,1]
    truth=[r["intensity"] for r in b]
    baseline=np.mean([r["intensity"] for r in a])
    im=dict(intensity.routeguardian_metadata,holdout_auc=float(roc_auc_score(truth,pred)),
            holdout_brier=float(brier_score_loss(truth,pred)),
            baseline_brier=float(brier_score_loss(truth,np.full(len(b),baseline))))
    try:
        gate(metrics)
        passed=True
    except ValueError:
        passed=False
    report=dict(status="experimental",provenance="machine-weak-v1",training=len(a),holdout=len(b),
                counts=counts,sklearn=sklearn.__version__,metrics=metrics,intensity_metrics=im,
                text_gate=passed,intensity_gate=im["holdout_auc"]>.5 and im["holdout_brier"]<im["baseline_brier"],
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [QUEUE, OUT/"text_classifier_v1.pkl",intensity_path]})
    (OUT/"model_card.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print(im,flush=True)
    print("Experimental gates:", {"classifier": passed, "intensity": report["intensity_gate"]})


if __name__=="__main__":
    run()
