import hashlib
import json
import pickle

import numpy as np
import pytest
import sklearn
from sklearn.dummy import DummyClassifier

from ml import artifacts_io, classifier
from ml.train.corpus import LABELS
from ml.train.text_trainer import gate, psi, train_release


def test_artifact_integrity_and_fallback(tmp_path, monkeypatch, caplog):
    path = tmp_path / artifacts_io.TEXT.name
    monkeypatch.setattr(classifier, "TEXT", path)
    assert classifier.classify_event("test").model_version is None
    assert "heuristic" in caplog.text
    fake = DummyClassifier(strategy="prior").fit(np.ones((12, 1)), list(LABELS))
    path.write_bytes(pickle.dumps(fake))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path/"model_card.json").write_text(json.dumps(dict(status="qualified",
        sklearn=sklearn.__version__, metrics={}, artifacts={path.name: dict(sha256=sha,version="unit-test")})))
    artifacts_io.load.cache_clear()
    prediction = classifier.classify_event("test")
    assert prediction.method == artifacts_io.METHOD
    assert prediction.artifact_hash == sha and prediction.model_version == "unit-test"
    assert sum(prediction.scores.values()) == pytest.approx(1.)
    path.write_bytes(b"corrupt")
    artifacts_io.load.cache_clear()
    assert classifier.classify_event("test").method == "heuristic"
    assert "hash mismatch" in caplog.text
    artifacts_io.load.cache_clear()


def test_release_gates(tmp_path):
    quality = dict(macro_f1=.78, brier=.1, baseline_brier=.5,
                   classes={k: {"recall": .75} for k in LABELS})
    gate(quality)
    for change in [dict(macro_f1=.69), dict(brier=.5), dict(brier=float("nan")),
                   dict(classes={**quality["classes"],"cyber":{"recall":.39}})]:
        with pytest.raises(ValueError):
            gate({**quality, **change})
    with pytest.raises(ValueError,match="Regression"):
        gate(quality,{**quality,"macro_f1":.79})
    with pytest.raises(ValueError,match="blocked"):
        train_release([], tmp_path/"candidate")
    assert not (tmp_path/"candidate").exists()
    assert psi({"safe":500},{"safe":500}) == 0
    assert psi({"safe":500},{"cyber":500}) > .25


def test_machine_targets_never_create_review_fields():
    from ml.train.automated import prepare
    from ml.train.corpus import checked
    row = dict(domain="headline", source="gdelt", review_source="gdelt-weak",
               suggested_labels=["conflict"], suggested_intensity=1, event_id="test",
               source_url="https://example.invalid/", raw_text="Example report")
    machine, = prepare([row])
    assert machine["labels"] == ["conflict"] and "target" not in machine and machine["provenance"] == "machine-weak-v1"
    with pytest.raises(ValueError):
        list(checked([machine]))
    with pytest.raises(ValueError):
        list(prepare([row, row]))
