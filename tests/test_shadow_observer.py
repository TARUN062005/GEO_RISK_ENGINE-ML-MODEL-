import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ml.inference import shadow
from scripts.shadow_audit import summarize


def test_disabled(monkeypatch):
    monkeypatch.delenv("SHADOW_ML_ENABLED", raising=False)
    thread = Mock()
    monkeypatch.setattr(shadow, "Thread", thread)
    shadow.observe("hello", None)
    thread.assert_not_called()


@pytest.mark.parametrize("error", [FileNotFoundError(), ImportError()])
def test_missing_assets(monkeypatch, caplog, error):
    monkeypatch.setattr(shadow, "_failed", False)
    monkeypatch.setattr(shadow, "load_model", Mock(side_effect=error))
    shadow._consume("setfit")
    row = json.loads(caplog.records[-1].message)
    assert row["production_eligible"] is False and row["status"] == "experimental-ai"
    assert row["error"] == type(error).__name__ and shadow._failed


def test_audit():
    def row(model, item, keyword, labels):
        return json.dumps(dict(shadow_ml=True, **shadow.FLAGS, model=model, item=item,
                               keyword=keyword, predictions=labels,
                               scores=dict(military=.2, safe=.4, piracy=None)))
    report = summarize([row("SetFit","1","military",["safe","military"]),
                        row("DeBERTa-v3-small","1","military",["safe"]),
                        row("SetFit","2","piracy",[])])
    assert report["safe_with_other_labels"]["SetFit"] == 1
    assert report["pairs"]["keyword vs SetFit"]["unsupported"] == 1
    assert report["pairs"]["SetFit vs DeBERTa-v3-small"]["military_disagreements"] == 1


def test_pipeline_unchanged(monkeypatch):
    from ml.inference import pipeline
    monkeypatch.setattr(pipeline, "extract_locations", lambda text: SimpleNamespace(
        entities=[], unique_locations=[], method="test"))
    items = [("event", "Military exercises begin")]
    def run():
        return pipeline.run_ml_inference(*items[0]), pipeline.run_ml_inference_batch(items)
    monkeypatch.delenv("SHADOW_ML_ENABLED", raising=False)
    before = run()
    monkeypatch.setenv("SHADOW_ML_ENABLED", "true")
    monkeypatch.setattr(shadow, "_worker", object())
    queue = Mock()
    monkeypatch.setattr(shadow, "_queue", queue)
    assert run() == before
    assert queue.put_nowait.call_count == 2


@pytest.mark.parametrize("risk", sorted(shadow.RISK_LABELS))
def test_risk_precedes_safe_without_mutating_raw(risk):
    raw = ["safe", risk]
    assert shadow.resolve_labels(raw) == [risk]
    assert raw == ["safe", risk]


@pytest.mark.parametrize("raw, expected", [
    ([], []),
    (["safe"], ["safe"]),
    (["military", "safe", "conflict"], ["military", "conflict"]),
    (["disaster", "diplomacy"], ["disaster", "diplomacy"]),
    (["safe", "relevance"], ["safe", "relevance"]),
])
def test_resolution_preserves_abstentions_and_multiple_risks(raw, expected):
    assert shadow.resolve_labels(raw) == expected
    assert shadow.resolve_labels(expected) == expected


def test_shadow_logs_both_outputs(monkeypatch, caplog):
    import logging
    from queue import Queue
    queue = Queue()
    queue.put(("sample", "military", .8, ("military", "piracy"), None))
    monkeypatch.setattr(shadow, "_queue", queue)
    monkeypatch.setenv("SHADOW_SETFIT_MILITARY_THRESHOLD", "0.025")
    card = dict(fingerprint="demo", thresholds={"safe": .3, "military": .5})
    monkeypatch.setattr(shadow, "load_model", lambda family: (card,))
    monkeypatch.setattr(shadow, "predict", lambda *args: (
        {"safe": .7, "military": .9}, ["safe", "military"]))
    # End the synchronous worker loop after the first record.
    monkeypatch.setattr(queue, "get", Mock(side_effect=[queue.get(), SystemExit()]))
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit):
        shadow._consume("setfit")
    row = json.loads(caplog.records[-1].message)
    assert row["predictions"] == ["safe", "military"]
    assert row["resolved_labels"] == ["military"]
    assert row["hybrid_labels"] == ["military", "piracy"]
    assert row["coverage_status"] == "unsupported_risk_signal"
    assert row["safe_to_assert"] is False
    assert row["scores"]["safe"] == .7
    assert row["stored_thresholds"] == card["thresholds"]
    assert row["thresholds"]["military"] == .025


def test_setfit_override_is_opt_in_and_isolated(monkeypatch):
    key = "SHADOW_SETFIT_MILITARY_THRESHOLD"
    stored = {"military": .013404, "safe": .28}
    monkeypatch.delenv(key, raising=False)
    assert shadow.active_thresholds("SetFit", stored) == stored
    monkeypatch.setenv(key, "0.025")
    assert shadow.active_thresholds("SetFit", stored) == {"military": .025, "safe": .28}
    assert stored["military"] == .013404
    assert shadow.active_thresholds("DeBERTa-v3-small", stored) == stored
    assert shadow.active_thresholds("SetFit", {"military": None})["military"] is None
    for invalid in ("nan", "1.1", "0", "bad"):
        monkeypatch.setenv(key, invalid)
        assert shadow.active_thresholds("SetFit", stored) == stored


def test_military_score_between_cutoffs(monkeypatch):
    import math
    import numpy as np

    stored = {"military": .013404}
    tokenizer = Mock(return_value=dict(input_ids=np.array([1]), attention_mask=np.array([1])))
    session = Mock()
    session.run.return_value = [[[math.log(.02 / .98)]]]
    card = dict(max_length=96, output_order=["military"],
                calibration={"military": {"a": 1, "b": 0}}, thresholds=stored)
    scores, raw = shadow.predict((card, tokenizer, session), "sample")
    assert raw == ["military"]
    monkeypatch.setenv("SHADOW_SETFIT_MILITARY_THRESHOLD", ".025")
    active = dict(card, thresholds=shadow.active_thresholds("SetFit", stored))
    assert shadow.predict((active, tokenizer, session), "sample") == (scores, [])
    assert card["thresholds"]["military"] == .013404


@pytest.mark.parametrize("label", ["piracy", "cyber", "shipping", "airspace", "terrorism",
                                  "conflict", "border_disruption", "port_closure"])
def test_keyword_risk_overrides_ml_safe(label):
    result = SimpleNamespace(label=label, scores={label: .8, "military": 0})
    risks = shadow.keyword_risks(result)
    resolved = ["safe"]
    assert shadow.hybrid_labels(resolved, risks) == [label]
    assert resolved == ["safe"]
    assert shadow.hybrid_labels([], risks) == [label]


def test_secondary_keyword_survives():
    result = SimpleNamespace(label="shipping", scores={"shipping": .8, "piracy": .5})
    risks = shadow.keyword_risks(result)
    assert shadow.hybrid_labels(["safe"], risks) == ["shipping", "piracy"]
    assert shadow.hybrid_labels(["shipping", "military"], risks) == ["shipping", "piracy", "military"]


def test_no_keyword_hit_keeps_ml_decision():
    risks = shadow.keyword_risks(SimpleNamespace(label="unclassified", scores={"cyber": 0}))
    assert shadow.hybrid_labels(["safe"], risks) == ["safe"]
    assert shadow.hybrid_labels([], risks) == []


@pytest.mark.parametrize("cue", [
    "cyber", "Cyberattack", "vulnerability", "exploitation", "ransomware",
    "malware", "airspace", "NOTAM", "piracy", "port closure", "terrorism",
])
def test_uncalibrated_cue_vetoes_safe_only(cue):
    labels = ["safe"]
    assert shadow.coverage(cue, labels, {"safe": .9}, {"safe": .3}) == (
        "insufficient_coverage", False)
    assert labels == ["safe"]


def test_generic_vulnerability_no_fabricated_cyber_label():
    from ml.classifier_heuristic import _heuristic_classify
    text = "Vendor publishes vulnerability assessment guidance"
    kw = _heuristic_classify(text)
    assert kw.label == "unclassified"
    raw = ["safe"]
    resolved = shadow.resolve_labels(raw)
    hybrid = shadow.hybrid_labels(resolved, shadow.keyword_risks(kw))
    assert shadow.coverage(text, hybrid, {"safe": .91, "cyber": None},
                           {"safe": .3, "cyber": None}) == ("insufficient_coverage", False)
    assert raw == resolved == hybrid == ["safe"]


def test_row_56_keyword_overrides_safe():
    from ml.classifier_heuristic import _heuristic_classify
    text = "Active exploitation of vulnerability affecting Microsoft .NET Framework ASP.NET"
    kw = _heuristic_classify(text)
    assert kw.label == "cyber"
    raw = ["safe"]
    resolved = shadow.resolve_labels(raw)
    hybrid = shadow.hybrid_labels(resolved, shadow.keyword_risks(kw))
    assert shadow.coverage(text, hybrid, {"safe": .91, "cyber": None},
                           {"safe": .3, "cyber": None}) == ("unsupported_risk_signal", False)
    assert hybrid == ["cyber"]
    assert raw == resolved == ["safe"]


def test_coverage_distinguishes_safe_risk_and_abstention():
    scores = {"safe": .8, "military": .1}
    thresholds = {"safe": .3, "military": .05}
    assert shadow.coverage("Annual book fair opens", ["safe"], scores, thresholds) == (
        "insufficient_coverage", False)
    assert shadow.coverage("No evidence", [], scores, thresholds) == (
        "insufficient_coverage", False)
    assert shadow.coverage("Joint drills", ["military"], scores, thresholds) == (
        "supported", False)
    assert shadow.coverage("New advisory", ["cyber"], scores, thresholds) == (
        "unsupported_risk_signal", False)


def test_calibration_alone_is_insufficient():
    assert shadow.coverage("NOTAM", ["safe"], {"airspace": .01, "safe": .9},
                           {"airspace": .5, "safe": .3}) == ("insufficient_coverage", False)


@pytest.mark.parametrize("source", [
    "https://www.ncsc.gov.uk/news/notice", "cisa.gov", "https://alerts.cisa.gov/",
    "UK NCSC", "CISA", "ukmto.org", "www.recaap.org", "ReCAAP ISC",
])
def test_advisory_veto(source):
    labels = ["safe"]
    domain = shadow.advisory_domain(None, source)
    assert shadow.coverage("Incident affecting customers", labels, {"safe": .9},
                           {"safe": .3}, domain) == ("insufficient_coverage", False)
    assert labels == ["safe"]


@pytest.mark.parametrize("source, expected", [
    ("easa.europa.eu", "airspace"),
    ("https://www.easa.europa.eu/en/notice", "airspace"),
    ("pancanal.com", "shipping"),
    ("https://www.pancanal.com/en/notice", "shipping"),
])
def test_cueless_transport_advisory_veto(source, expected):
    domain = shadow.advisory_domain(source)
    assert domain == expected
    assert shadow.coverage("Updated guidance for operators", ["safe"], {"safe": .9},
                           {"safe": .3}, domain) == ("insufficient_coverage", False)


@pytest.mark.parametrize("source", [None, "https://example.org/cisa.gov",
                                    "ncsc.gov.uk.example.org", "notcisa.gov",
                                    "easa.europa.eu.example.org", "notpancanal.com"])
def test_uncertified_non_advisory_abstains(source):
    assert shadow.coverage("Annual book fair opens", ["safe"], {"safe": .9},
                           {"safe": .3}, shadow.advisory_domain(source)) == ("insufficient_coverage", False)


@pytest.mark.parametrize("text", ["Operator update", "NOTAM", "Vulnerability advisory"])
def test_calibrated_rare_heads_do_not_authorize_safe(text):
    # Same decision boundary as the staged proposal, without loading private data.
    thresholds = dict.fromkeys(shadow.RISK_LABELS, .5)
    thresholds["safe"] = .3
    scores = dict.fromkeys(shadow.RISK_LABELS, .01)
    scores["safe"] = .9
    assert shadow.coverage(text, ["safe"], scores, thresholds) == (
        "insufficient_coverage", False)


def test_safe_requires_complete_verified_recall_and_current_calibration(monkeypatch):
    thresholds = dict.fromkeys(shadow.RISK_LABELS, .5)
    thresholds["safe"] = .3
    scores = dict.fromkeys(shadow.RISK_LABELS, .01)
    scores["safe"] = .9
    audit = dict.fromkeys(thresholds, (18, 20))
    key = ("model-hash", "card-hash")
    monkeypatch.setitem(shadow.VERIFIED_RECALL, key, audit)
    def allowed():
        return shadow.coverage("Book fair", ["safe"], scores, thresholds,
                               artifact=key)[1]
    assert allowed()
    for bad in [None, (17, 20), (1, 1), (21, 20), (0, 0)]:
        audit["shipping"] = bad
        assert not allowed()
    audit["shipping"] = (20, 20)
    scores["shipping"] = None
    assert not allowed()
    scores["shipping"] = .5
    assert not allowed()
    scores["shipping"] = .01
    thresholds["shipping"] = None
    assert not allowed()
    assert shadow.coverage("Boarding", ["piracy"], scores, thresholds) == (
        "supported", False)
