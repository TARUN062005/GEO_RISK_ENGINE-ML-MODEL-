"""Private CPU replay. Never opens a final exam."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from ml.classifier_heuristic import _heuristic_classify
from ml.inference.context_rules import tighten
from ml.inference.shadow import keyword_risks, resolve_labels, hybrid_labels

ROOT = Path("data/candidate-ai-staging")


def rows(name):
    with (ROOT / (name + ".jsonl")).open(encoding="utf8") as stream:
        return [r for r in map(json.loads, stream) if "unknown" not in r["labels"]]


def targets(data, names):
    return np.array([[k in r["labels"] for k in names] for r in data])


def score(data, names, probabilities, thresholds, context=False, gate=False):
    pred = []
    for row, scores in zip(data, probabilities, strict=True):
        text = row["headline"]
        risks = keyword_risks(_heuristic_classify(text))
        if context:
            risks = tighten(text, risks)
        raw = [k for k, hit in zip(names, scores >= thresholds) if hit]
        labels = hybrid_labels(resolve_labels(raw), risks)
        if gate and "shipping" not in tighten(text, labels):
            labels = [k for k in labels if k != "shipping"]
        pred.append([k in labels for k in names])
    truth = targets(data, names)
    pred = np.array(pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, pred, average=None, zero_division=0)
    print("macro", f1.mean(), "rare", (truth[-100:] & pred[-100:]).sum(),
          "military FP", pred[-100:, names.index("military")].sum())
    print("P/R/F1/FP", dict(zip(names, np.column_stack(
        [precision, recall, f1, (~truth & pred).sum(0)]).round(3).tolist())))


def main():
    params = json.loads((ROOT / "hybrid-3282-lock.json").read_text())["params"]
    names = list(params)
    train = rows("colab-final-export/train_expanded")
    cal = rows("kaggle-train-only/calibration") + rows("qualification-205/calibration")
    dev = rows("kaggle-train-only/dev") + rows("qualification-205/dev")
    print(names)
    for data in (train, cal, dev):
        print(len(data), targets(data, names).sum(0))
    logits = np.load(ROOT / "qualification-205/DeBERTa-v3-small.npy")
    assert logits.shape == (len(cal)+len(dev)+7, 13)
    get = lambda field: np.array([params[k][field] for k in names])
    probs = expit(logits[len(cal):-7, :-1] * get("a") + get("b"))
    y = targets(dev, names)
    print("DeBERTa Brier / prevalence", ((probs-y)**2).mean(),
          ((targets(cal, names).mean(0)-y)**2).mean())
    print("keyword")
    score(dev, names, np.zeros_like(probs), get("threshold"))
    for ctx, gate in [(False, False), (True, False), (True, True)]:
        score(dev, names, probs, get("threshold"), ctx, gate)
    print("Fresh calibration-only logistic fit")
    calibrated, thresholds = [], []
    for j, target in enumerate(targets(cal, names).T):
        lr = LogisticRegression(random_state=42).fit(logits[:len(cal), j:j+1], target)
        cp = lr.predict_proba(logits[:len(cal), j:j+1])[:, 1]
        dp = lr.predict_proba(logits[len(cal):-7, j:j+1])[:, 1]
        calibrated.append(dp)
        threshold = .5
        if min(target.sum(), (~target).sum()) >= 20 and lr.coef_[0,0] > 0:
            precision, recall, cuts = precision_recall_curve(target, cp)
            f1 = 2*precision*recall / np.maximum(precision+recall, 1e-15)
            threshold = cuts[f1[:-1].argmax()]
        thresholds.append(threshold)
    print("thresholds", np.round(thresholds, 5))
    score(dev, names, np.array(calibrated).T, thresholds, True, True)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    texts = lambda data: [r["headline"] for r in data]
    clf = OneVsRestClassifier(LogisticRegression(class_weight="balanced", random_state=42))
    clf.fit(vec.fit_transform(texts(train)), targets(train, names))
    cp = clf.predict_proba(vec.transform(texts(cal)))
    dp = clf.predict_proba(vec.transform(texts(dev)))
    thresholds = []
    for y, p in zip(targets(cal, names).T, cp.T):
        precision, recall, cuts = precision_recall_curve(y, p)
        f1 = 2*precision*recall / np.maximum(precision+recall, 1e-15)
        thresholds.append(cuts[f1[:-1].argmax()] if min(y.sum(), (~y).sum()) >= 20 else .5)
    print("linear hybrid")
    score(dev, names, dp, thresholds, True)
    y = targets(dev, names)
    print("Brier model / prevalence", ((dp-y)**2).mean(),
          ((targets(cal, names).mean(0)-y)**2).mean())


if __name__ == "__main__":
    main()
