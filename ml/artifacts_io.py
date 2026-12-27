"""Only deserialize the two trusted, released artifacts after verifying their manifest."""
import hashlib
import json
import logging
import pickle
from functools import lru_cache
from pathlib import Path

EXPERIMENTAL_AI = "experimental-ai"
ROOT = Path(__file__).parent / "artifacts"
TEXT = ROOT / "text_classifier_v1.pkl"
INTENSITY = ROOT / "intensity_lr.pkl"
METHOD = "tfidf_calibrated_logreg_v1"
log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def load(path):
    try:
        card = json.loads((path.parent / "model_card.json").read_text(encoding="utf8"))
        if card["status"] != "qualified":
            raise ValueError("no qualified release")
        meta = card["artifacts"][path.name]
        if meta.get("status") == EXPERIMENTAL_AI:
            raise ValueError("experimental-ai cannot run in production")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != meta["sha256"]:
            raise ValueError("artifact hash mismatch")
        import sklearn
        if sklearn.__version__ != card["sklearn"]:
            raise ValueError("scikit-learn version mismatch")
        model = pickle.loads(content)
        from ml.train.corpus import LABELS
        expected = set(LABELS) if path.name == TEXT.name else {0, 1}
        if set(model.classes_) != expected or not callable(model.predict_proba):
            raise ValueError("invalid class contract")
        log.info("Loaded %s %s", path.name, meta["version"])
        return model, meta, card["metrics"]
    except Exception as exc:
        log.warning("Using %s fallback for %s (%s)",
                    "heuristic" if path.name == TEXT.name else "rule_based", path.name, exc)
        return None, {}, {}


def status():
    _, text, metrics = load(TEXT)
    _, intensity, _ = load(INTENSITY)
    return dict(method=METHOD if text else "heuristic", model_version=text.get("version"),
                artifact_hash=text.get("sha256"), macro_f1=metrics.get("macro_f1"),
                brier=metrics.get("brier"), intensity_method="logistic" if intensity else "rule_based",
                intensity_version=intensity.get("version"), intensity_hash=intensity.get("sha256"))
