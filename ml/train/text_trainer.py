"""Gated offline training. Only a complete passing candidate is made available."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
import subprocess
import tempfile

from ml.artifacts_io import ROOT, TEXT, INTENSITY, METHOD
from ml.train.corpus import CORPUS, LABELS, rows, require_corpus


def estimator():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])
    return CalibratedClassifierCV(make_pipeline(features, LogisticRegression(max_iter=500,
                                  class_weight="balanced")), cv=5, method="isotonic", ensemble=False)


def gate(metrics, previous=None):
    if not all(math.isfinite(x) for x in (metrics["macro_f1"], metrics["brier"], metrics["baseline_brier"])):
        raise ValueError("Invalid scores")
    if (metrics["macro_f1"] < .70 or metrics["brier"] >= metrics["baseline_brier"]
            or not all(metrics["classes"][k]["recall"] >= .40 for k in LABELS)):
        raise ValueError("Headline quality gate failed")
    if previous and (metrics["macro_f1"] < previous["macro_f1"] or metrics["brier"] > previous["brier"]):
        raise ValueError("Regression against previous release")


def evaluate(model, train_labels, test, truth):
    import numpy as np
    from sklearn.metrics import average_precision_score, classification_report
    from sklearn.preprocessing import label_binarize
    p = model.predict_proba(test)
    classes = model.classes_
    y = label_binarize(truth, classes=classes)
    base = np.mean(label_binarize(train_labels, classes=classes), axis=0)
    report = classification_report(truth, classes[p.argmax(axis=1)], output_dict=True, zero_division=0)
    bins = []
    confidence = p.max(axis=1)
    for i in range(10):
        mask = np.minimum(9, (confidence*10).astype(int)) == i
        if mask.any():
            bins.append(dict(bin=i, count=int(mask.sum()), confidence=float(confidence[mask].mean()),
                             accuracy=float((p.argmax(axis=1)[mask] == y.argmax(axis=1)[mask]).mean())))
    return dict(macro_f1=report["macro avg"]["f1-score"],
                brier=float(np.mean(np.sum((p-y)**2, axis=1))),
                baseline_brier=float(np.mean(np.sum((base-y)**2, axis=1))),
                calibration=bins, classes={str(c): dict(report[c], pr_auc=float(
                    average_precision_score(y[:, j], p[:, j]))) for j, c in enumerate(classes)})


def fit_intensity(train_rows, x, y, path):
    import numpy as np
    from sklearn.model_selection import cross_val_predict
    from ml.ner import extract_locations
    from ml.scoring import IntensityInput, count_high_severity_keywords, extract_intensity_features
    from ml.train.intensity_trainer import train
    # Compute confidence without exposing the classifier to the row being scored.
    p = cross_val_predict(estimator(), x, y, method="predict_proba", cv=5)
    names = np.unique(y)
    features = [extract_intensity_features(IntensityInput(
        names[a.argmax()], float(a.max()), len(extract_locations(text).entities),
        len(text), count_high_severity_keywords(text))) for text, a in zip(x, p)]
    train(np.asarray(features), np.array([r["reviewed_intensity"] for r in train_rows]), path)
    return pickle.loads(path.read_bytes()).routeguardian_metadata


def psi(previous, current):
    def share(counts, label):
        return (counts.get(label, 0)+.5)/(sum(counts.values())+.5*len(LABELS))
    return sum((a-b)*math.log(a/b) for a,b in
               ((share(previous,k), share(current,k)) for k in LABELS))


def train_release(records, output, scheduled=False):
    data = require_corpus(records)
    import sklearn
    from sklearn.model_selection import train_test_split
    previous = json.loads((ROOT/"model_card.json").read_text(encoding="utf8"))
    old = previous if previous.get("status") == "qualified" else {}
    counts = Counter(r["reviewed_label"] for r in data)
    prior = old.get("dataset", {}).get("counts", {})
    if scheduled and prior and len(data)-sum(prior.values()) < 300 and psi(prior, counts) <= .25:
        print("Below retrain triggers")
        return
    if output.exists():
        raise ValueError("Choose a fresh staging directory")
    data.sort(key=lambda r: r["event_id"])
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    train, test = train_test_split(data, test_size=.2, random_state=42,
                                   stratify=[r["reviewed_label"] for r in data])
    x, y = [r["raw_text"] for r in train], [r["reviewed_label"] for r in train]
    model = estimator().fit(x,y)
    metrics = evaluate(model, y, [r["raw_text"] for r in test], [r["reviewed_label"] for r in test])
    gate(metrics, old.get("metrics"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"candidate"
        stage.mkdir()
        (stage/TEXT.name).write_bytes(pickle.dumps(model))
        intensity = fit_intensity(train, x, y, stage/INTENSITY.name)
        prior_intensity = old.get("intensity_metrics")
        if prior_intensity and (intensity["auc"] < prior_intensity["auc"] or intensity["brier"] > prior_intensity["brier"]):
            raise ValueError("Intensity regression")
        artifacts = {}
        for filename, prefix in [(TEXT.name, METHOD), (INTENSITY.name, "intensity_lr_v1")]:
            sha = hashlib.sha256((stage/filename).read_bytes()).hexdigest()
            artifacts[filename] = dict(version=prefix+"-"+sha[:12], sha256=sha)
        card = dict(status="qualified", trained_at=datetime.now(timezone.utc).isoformat(),
                    git_sha=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    sklearn=sklearn.__version__, metrics=metrics, intensity_metrics=intensity,
                    dataset=dict(n_samples=len(data), counts=counts, sha256=digest,
                                 provenance="human", holdout=len(test), seed=42),
                    artifacts=artifacts, expanded_review=previous.get("expanded_review"),
                    external_validation=previous.get("external_validation"),
                    weak_supervision=previous.get("weak_supervision"))
        (stage/"model_card.json").write_text(json.dumps(card, indent=2, allow_nan=False), encoding="utf8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=Path("data/candidate"))
    parser.add_argument("--scheduled", action="store_true")
    args = parser.parse_args()
    try:
        train_release(rows(args.corpus) if args.corpus.exists() else (), args.output, args.scheduled)
    except ValueError as e:
        raise SystemExit(str(e))
