from queue import Queue

import pytest

from ml.classifier_heuristic import _heuristic_classify
from ml.inference import portfolio as p, shadow


@pytest.fixture
def bundle(monkeypatch):
    monkeypatch.setattr(p, "_counts", p.Counter())
    monkeypatch.setenv("ML_BUNDLE", "private")
    monkeypatch.setenv("ML_MANIFEST_SHA256", "bad")
    return ({"version": "fixture", "files": {"model.onnx": "abc"}}, None, None)


def test_rollback_and_unreleased(monkeypatch, bundle):
    text = "pirates attack vessel"
    original = _heuristic_classify(text)
    monkeypatch.delenv("ML_MODE", raising=False)
    assert p.apply(text, original) is original
    monkeypatch.setenv("ML_MODE", "active")
    assert p.apply(text, original) == original
    assert p.status()["counts"]["fallback"] == 1


def test_manifest_pin(tmp_path):
    (tmp_path / "portfolio.json").write_text("{}")
    with pytest.raises(ValueError, match="Untrusted"):
        p.load_bundle(tmp_path, "invalid", False)


def test_shadow_and_active(monkeypatch, bundle):
    monkeypatch.setattr(p, "load_bundle", lambda *args: bundle)
    monkeypatch.setattr(p, "predict", lambda *args: (dict.fromkeys(p.RISK_LABELS | {"safe"}, .9), ["safe", "cyber"]))
    original = _heuristic_classify("Port closure")
    monkeypatch.setenv("ML_MODE", "shadow")
    assert p.apply("Port closure", original) is original
    monkeypatch.setenv("ML_MODE", "active")
    result = p.apply("Port closure", original)
    assert "cyber" in result.labels and "safe" not in result.labels
    assert result.label_source == p.SOURCE and result.artifact_hash == "abc"


def test_abstain(bundle):
    result = p.combine("Routine", _heuristic_classify("Routine"), ["safe"],
                       {"safe": .99}, bundle[0])
    assert result.label == "unclassified" and result.labels == []


def test_bounded_drain(monkeypatch):
    queue = Queue()
    monkeypatch.setattr(shadow, "_queue", queue)
    queue.put(1)
    assert not shadow.drain(0)
    queue.get()
    queue.task_done()
    assert shadow.drain(0)


@pytest.mark.parametrize("scores", [{}, {"cyber":float("nan")}])
def test_partial_prediction_falls_back(scores, monkeypatch, bundle):
    monkeypatch.setenv("ML_MODE", "active")
    monkeypatch.setattr(p, "load_bundle", lambda *args: bundle)
    monkeypatch.setattr(p, "predict", lambda *args: (scores, ["cyber"]))
    original = _heuristic_classify("Port closure")
    assert p.apply("Port closure", original) is original
    assert p.status()["counts"] == {"fallback": 1}
