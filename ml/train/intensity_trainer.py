"""
ml/train/intensity_trainer.py
-----------------------------
Offline Training Pipeline — Intensity Scorer (Log2)

Updated from Log1: train_intensity_model() has moved from ml/scoring.py
into this dedicated training module. ml/scoring.py is now inference-only.

Run offline via:
    python -m ml.train.intensity_trainer

Never imported during API startup or ingestion.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np  # type: ignore

logger = logging.getLogger(__name__)

from ml.train.corpus import MIN_ROWS, require_corpus

ARTIFACT_PATH = Path(__file__).parent.parent / "artifacts" / "intensity_lr.pkl"


def train(X: np.ndarray, y: np.ndarray, save_path: Path = ARTIFACT_PATH) -> None:
    """
    Train and persist a LogisticRegression intensity scorer.

    Args:
        X: Feature matrix, shape (n_samples, 6).
           Build with ml.scoring.extract_intensity_features().
        y: Binary labels (0=low intensity, 1=high intensity).
        save_path: Path to write the serialized sklearn Pipeline.
    """
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.preprocessing import StandardScaler      # type: ignore
    from sklearn.pipeline import Pipeline                 # type: ignore
    from sklearn.model_selection import cross_val_score   # type: ignore

    if X.ndim != 2 or X.shape[1] != 6 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("Expected six finite features per reviewed sample")
    if save_path.resolve() == ARTIFACT_PATH.resolve() and len(y) < MIN_ROWS:
        raise ValueError("Insufficient reviewed samples for production")
    if set(y) != {0, 1} or min((y == k).sum() for k in (0, 1)) < 5:
        raise ValueError("Five-fold evaluation requires five reviewed samples per class")
    # Preserve prevalence for calibrated probabilities on imbalanced event data.
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, max_iter=500)),
    ])

    # Cross-validate before persisting
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    logger.info("CV ROC-AUC: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

    brier = -cross_val_score(clf, X, y, cv=5, scoring="neg_brier_score", error_score="raise")
    logger.info("CV Brier score: %.4f", brier.mean())
    if (not np.isfinite(cv_scores).all() or not np.isfinite(brier).all()
            or cv_scores.mean() <= 0.5 or brier.mean() >= y.var()):
        raise ValueError("Validation did not beat baseline")
    clf.fit(X, y)
    clf.routeguardian_metadata = {"version": "intensity-v1", "features": 6,
                                   "auc": float(cv_scores.mean()), "brier": float(brier.mean())}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(clf, f)

    logger.info("Saved intensity model to %s  (CV AUC=%.4f)", save_path, cv_scores.mean())


def build_training_data_from_mongo(
    mongo_uri: str,
    db_name: str = "geo_risk",
    collection: str = "geo_events",
    min_confidence: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pull labeled events from MongoDB and convert to (X, y) training arrays.

    Use only explicit human decisions. Never derive targets from inferred intensity.
    """
    from pymongo import MongoClient
    from ml.scoring import extract_intensity_features, IntensityInput, count_high_severity_keywords
    from scripts.review import ELIGIBLE, snapshot

    with MongoClient(mongo_uri, tz_aware=True) as client:
        docs = list(client[db_name][collection].find(
            {**ELIGIBLE, "review_source": "human", "ml.label_confidence": {"$gte": min_confidence}},
        ))
    require_corpus(snapshot(doc) for doc in docs)
    logger.info("Fetched %d training samples from MongoDB.", len(docs))

    X_rows, y_rows = [], []
    for doc in docs:
        ml = doc["ml"]
        inp = IntensityInput(
            event_label=ml["label"],
            classifier_confidence=ml["label_confidence"],
            ner_entity_count=len(ml.get("location_names", [])),
            text_length=len(doc.get("raw_text", "")),
            keyword_hits=count_high_severity_keywords(doc.get("raw_text", "")),
        )
        X_rows.append(extract_intensity_features(inp))
        y_rows.append(doc["reviewed_intensity"])

    return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32)


if __name__ == "__main__":
    from config.settings import MONGO_URI, MONGO_DB, MONGO_COLLECTION
    logging.basicConfig(level=logging.INFO)
    X, y = build_training_data_from_mongo(MONGO_URI, MONGO_DB, MONGO_COLLECTION)
    train(X, y)
