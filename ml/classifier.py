"""Prediction facade for the ingestion worker."""
from ml.artifacts_io import load, TEXT, METHOD
from ml.classifier_heuristic import ClassificationResult, affected_modes, _heuristic_classify


def classify_batch(texts):
    if not texts:
        return []
    model, meta, _ = load(TEXT)
    if model is None:
        return [_heuristic_classify(text) for text in texts]
    import numpy as np
    probs = model.predict_proba(texts)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid probabilities")
    results = []
    for row in probs:
        scores = dict(zip(map(str, model.classes_), map(float, row)))
        label = max(scores, key=scores.get)
        results.append(ClassificationResult(label, scores[label], scores, METHOD,
                                            meta["version"], meta["sha256"]))
    return results


def classify_event(text):
    return classify_batch([text])[0]
